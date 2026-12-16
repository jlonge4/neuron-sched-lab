"""Closed-loop replay of the vllm-neuron hc bench matrix through the real NeuronScheduler.

Run with PYTHONPATH=<vllm-neuron worktree>:<neuron-sched-lab/vllm>. The scheduler code is the
shipped code of that worktree; only the model runner is fake. Step times come from tables measured
on device (bench JSONs in jlonge4/vllm-neuron combined-v1 bench/final), see COSTS below.

Client: like `vllm bench serve --max-concurrency c --request-rate inf --ignore-eos`: N requests,
at most c in flight, the next one is sent when one finishes.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

from simlab.harness import EngineCfg, ReqSpec, _make_request, _kv_cache_config  # noqa: E402
from simlab.harness import resolve_model  # noqa: E402
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig  # noqa: E402
from vllm.v1.structured_output import StructuredOutputManager  # noqa: E402
from vllm_neuron.vllm.core.scheduler import NeuronScheduler  # noqa: E402


def build_scheduler(cfg: EngineCfg, chunked: bool = False, long_thresh: int = 0):
    model_config = ModelConfig(model=str(resolve_model("vllm", cfg.model).config_dir),
                               skip_tokenizer_init=True, max_model_len=cfg.max_model_len,
                               dtype="bfloat16")
    sc = dict(max_num_seqs=cfg.max_num_seqs, max_num_batched_tokens=cfg.max_num_batched_tokens,
              max_model_len=cfg.max_model_len, is_encoder_decoder=False, async_scheduling=False)
    if chunked:
        sc.update(enable_chunked_prefill=True, long_prefill_token_threshold=long_thresh)
    else:
        # vLLM's config check wants budget >= max_model_len without chunked prefill; the device
        # run had 8320 (vllm-neuron's platform allows it). Build with 9216, then set 8320.
        sc.update(enable_chunked_prefill=False, max_num_batched_tokens=cfg.max_model_len)
    scheduler_config = SchedulerConfig(**sc)
    nc = dict(cfg.neuron_config)
    if not chunked:
        nc["num_batched_tokens_buckets"] = list(nc["num_batched_tokens_buckets"][:-1]) + [cfg.max_model_len]
    cache_config = CacheConfig(block_size=cfg.block_size, cache_dtype="auto",
                               enable_prefix_caching=False)
    vllm_config = VllmConfig(model_config=model_config, scheduler_config=scheduler_config,
                             cache_config=cache_config, device_config=DeviceConfig("cpu"),
                             additional_config={"neuron_config": nc})
    vllm_config.cache_config.num_gpu_blocks = cfg.num_kv_blocks
    s = NeuronScheduler(vllm_config=vllm_config, kv_cache_config=_kv_cache_config(cfg),
                        structured_output_manager=StructuredOutputManager(vllm_config),
                        block_size=cfg.block_size, log_stats=True)
    s.max_num_scheduled_tokens = cfg.max_num_batched_tokens
    s.num_batched_tokens_buckets = list(cfg.neuron_config["num_batched_tokens_buckets"])
    return s
from vllm.v1.core.kv_cache_utils import init_none_hash  # noqa: E402
from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm_neuron.utils.bucket_utils import get_bucket_for_count  # noqa: E402


# ------------------------------------------------------------------ step costs (ms, 32 layers)
# Decode: median ITL of the hc cells, where nearly every token is a pure decode step at a known
# padded batch. ctx bucket 2048 for the 1024/512 shape, 9216 (max_model_len) for 8192/1024.
# B=1 at ctx 2048 comes from the bench3 c=1 TPOT. Points beyond the last measured bucket are
# extrapolated linearly from the last two (marked).
DECODE = {
    # stock A 31403d8
    "stock": {2048: {1: 9.34, 16: 12.39, 32: 15.34, 64: 21.93},
              9216: {1: 9.92, 4: 13.63, 8: 19.83, 16: 20.07, 32: 30.11}},
    # Fix 1 fb0ae33 (has D5b)
    "fix1": {2048: {1: 8.50, 16: 11.75, 32: 14.08, 64: 20.33},
             9216: {1: 9.36, 4: 12.97, 8: 17.54, 16: 18.94, 32: 28.88}},
}
# Prefill-only step: p0 + p1 * padded tokens + p2 * sum(prompt^2). Curvature p2 from the bench3
# c=1 TTFTs (1024 -> 58, 4096 bucket -> 191, 8192 -> 397 ms); p0, p1 refit on the hc host:
# 8192 -> 397 ms (c=1 TTFT) and 1024 -> 50 ms (stock 1024/512/16 TTFT p90 = about 14.5 prefills).
P2 = 9.76381e-07
P1 = ((397 - P2 * 8192 ** 2) - (50 - P2 * 1024 ** 2)) / 7168
P0 = 50 - P1 * 1024 - P2 * 1024 ** 2
# Mixed step (Fix 1, first-segment chunk next to B decode rows), from ITL p99/max of the cells
# where that step is the slowest one: chunk 1024 at B=16/32/64, chunk 8192 at B=4/8/16/32.
MIXED = {1024: {16: 66.7, 32: 68.0, 64: 74.6}, 8192: {4: 439.5, 8: 454.3, 16: 478.0, 32: 555.0}}


def _interp(table: dict, x: float) -> float:
    xs = sorted(table)
    if x <= xs[0]:
        if len(xs) > 1 and x < xs[0]:
            # below the first point: extend the first segment
            x0, x1 = xs[0], xs[1]
            return table[x0] + (table[x1] - table[x0]) * (x - x0) / (x1 - x0)
        return table[xs[0]]
    if x >= xs[-1]:
        x0, x1 = xs[-2], xs[-1]
        return table[x1] + (table[x1] - table[x0]) * (x - x1) / (x1 - x0)
    k = bisect.bisect_left(xs, x)
    x0, x1 = xs[k - 1], xs[k]
    return table[x0] + (table[x1] - table[x0]) * (x - x0) / (x1 - x0)


class Cost:
    def __init__(self, arm: str, decode_extra_ms: float = 0.0):
        self.arm = arm
        self.dec = DECODE["stock" if arm == "stock" else "fix1"]
        self.decode_extra_ms = decode_extra_ms

    def decode(self, bpad: int, ctx: int) -> float:
        tab = self.dec[2048] if ctx <= 2048 else self.dec[9216]
        return _interp(tab, bpad) + self.decode_extra_ms

    prefill_extra_ms = 0.0

    def prefill(self, padded_tokens: int, prompts: list[int]) -> float:
        return P0 + self.prefill_extra_ms + P1 * padded_tokens + P2 * sum(n * n for n in prompts)

    def mixed(self, chunk_bucket: int, bpad: int, padded_tokens: int, prompts: list[int]) -> float:
        if chunk_bucket in MIXED:
            m = _interp(MIXED[chunk_bucket], bpad)
            # several prompts packed in one chunk: same rows, less causal attention
            if len(prompts) > 1:
                m -= P2 * (chunk_bucket ** 2 - sum(n * n for n in prompts))
            return m
        # other chunk sizes: prefill of the chunk plus the measured mixed overhead at C=1024
        over = _interp(MIXED[1024], bpad) - self.prefill(1024, [1024])
        return self.prefill(padded_tokens, prompts) + over


# ------------------------------------------------------------------ policies

def make_scheduler(cfg: EngineCfg, policy: dict, arm: str):
    if arm == "stock":
        sched = build_scheduler(cfg)
    else:
        sched = build_scheduler(cfg, chunked=True, long_thresh=8192)
    if policy.get("kv_by_need"):
        # Admit by each request's own worst case (prompt + max_tokens), not max_model_len.
        pool_tokens = cfg.num_kv_blocks * cfg.block_size
        orig = sched.can_schedule
        sched._max_kv_concurrent = cfg.max_num_seqs

        def can_schedule(req, _orig=orig, _s=sched):
            if not _orig(req):
                return False
            held = sum(r.num_prompt_tokens + r.max_tokens for r in _s.running)
            held += sum(r.num_prompt_tokens + r.max_tokens for r in _s.waiting)
            return held + req.num_prompt_tokens + req.max_tokens <= pool_tokens

        sched.can_schedule = can_schedule
    if policy.get("interleave"):
        # After a prefill-only step, run one decode step before the next prefill
        # (sglang's --prefill-decode-interval 1). Stock graphs only, no model change.
        orig_schedule = sched.schedule
        sched._sim_last = None

        def schedule(_o=orig_schedule, _s=sched):
            has_dec = any(not _s._is_prefill_request(r) for r in _s.running)
            if _s._sim_last == "prefill" and has_dec:
                saved = list(_s.waiting)
                _s.waiting.clear()
                cs = _s.can_schedule
                _s.can_schedule = lambda r: False
                try:
                    return _o()
                finally:
                    _s.can_schedule = cs
                    _s.waiting.extendleft(reversed(saved))
            return _o()

        sched.schedule = schedule
    if policy.get("prefills_per_step"):
        sched.max_prefills_per_batch = policy["prefills_per_step"]
        if getattr(sched, "mixed_batching", False):
            # let several first-segment prompts share a mixed step (needs model support)
            def _is_mixed_step(scheduler_output, req_num_computed, _s=sched):
                npre = ndec = 0
                for rid in scheduler_output.num_scheduled_tokens:
                    r = _s.requests.get(rid)
                    if r is None:
                        continue
                    nc = req_num_computed.get(rid, r.num_computed_tokens)
                    if nc < _s._prefill_end(r):
                        npre += 1
                    else:
                        ndec += 1
                return npre >= 1 and ndec > 0
            sched._is_mixed_step = _is_mixed_step
    return sched


# ------------------------------------------------------------------ run

def run(arm: str, cfg: EngineCfg, isl: int, osl: int, conc: int, n: int, policy: dict,
        seed: int = 0, max_steps: int = 2_000_000) -> dict:
    cost = Cost(policy.get("decode_table", arm))
    cost.prefill_extra_ms = policy.get("prefill_extra_ms", 0.0)
    sched = make_scheduler(cfg, policy, arm)
    init_none_hash(sha256)
    rng = random.Random(seed)
    sent, done = 0, 0
    now = 0.0
    send_t, first_t, tok_t, fin_t = {}, {}, {}, {}
    kinds = {"prefill": 0, "decode": 0, "mixed": 0, "idle": 0}
    prefill_rows_hist: dict[int, int] = {}
    max_running = 0

    lag = policy.get("async_lag_steps", 2)
    pending: list = []   # [steps_left, request]

    def send():
        nonlocal sent
        rid = f"r{sent}"
        spec = ReqSpec(rid=rid, arrival_ms=now, prompt_len=isl, output_len=osl)
        req = _make_request(spec, None, rng)
        if lag and sched.has_requests():
            pending.append([lag, req])
        else:
            sched.add_request(req)
        send_t[rid] = now
        tok_t[rid] = []
        sent += 1

    while sent < min(conc, n):
        send()

    for _ in range(max_steps):
        if done >= n:
            break
        if pending:
            keep = []
            for item in pending:
                if item[0] <= 0:
                    sched.add_request(item[1])
                else:
                    keep.append(item)
            pending[:] = keep
        if not sched.has_requests():
            for item in pending:
                sched.add_request(item[1])
            pending.clear()
        if not sched.has_requests():
            now += 1.0
            kinds["idle"] += 1
            continue
        out = sched.schedule()
        sched_tokens = dict(out.num_scheduled_tokens)
        padded = getattr(out, "num_scheduled_tokens_padded", {}) or {}
        comp_before = {nr.req_id: nr.num_computed_tokens for nr in out.scheduled_new_reqs}
        cached = out.scheduled_cached_reqs
        if cached is not None:
            for k, rid in enumerate(cached.req_ids):
                comp_before[rid] = cached.num_computed_tokens[k]
        pre, dec = [], []
        for rid, t in sched_tokens.items():
            req = sched.requests[rid]
            (pre if comp_before.get(rid, 0) < sched._prefill_end(req) else dec).append(rid)
        max_running = max(max_running, len(sched.running))
        if pre:
            prompts = [sched_tokens[r] for r in pre]
            ptoks = sum(padded.get(r, sched_tokens[r]) for r in pre)
            prefill_rows_hist[len(pre)] = prefill_rows_hist.get(len(pre), 0) + 1
            if any(comp_before.get(r, 0) > 0 for r in pre):
                raise RuntimeError("continuation chunk: not modelled in this sim")
            if dec:
                kinds["mixed"] += 1
                bpad = get_bucket_for_count(len(dec), sched.mixed_decode_buckets)
                cbucket = get_bucket_for_count(sum(prompts), sched.mixed_chunk_buckets)
                dt = cost.mixed(cbucket, bpad, ptoks, prompts)
            else:
                kinds["prefill"] += 1
                dt = cost.prefill(ptoks, prompts)
        if hasattr(sched, "_sim_last"):
            sched._sim_last = "prefill" if (pre and not dec) else ("mixed" if pre else "decode")
        if pre:
            pass
        elif dec:
            kinds["decode"] += 1
            bpad = get_bucket_for_count(len(dec), sched.num_seqs_buckets)
            ctx = max(sched.requests[r].num_tokens for r in dec)
            dt = cost.decode(bpad, ctx)
        else:
            kinds["idle"] += 1
            dt = 1.0
        now += dt
        for item in pending:
            item[0] -= 1
        req_ids, sampled = [], []
        for rid in sched_tokens:
            req = sched.requests[rid]
            req_ids.append(rid)
            if req.num_computed_tokens >= req.num_tokens:
                sampled.append([1000])
                tok_t[rid].append(now)
                first_t.setdefault(rid, now)
            else:
                sampled.append([])
        mro = ModelRunnerOutput(req_ids=req_ids,
                                req_id_to_index={r: k for k, r in enumerate(req_ids)},
                                sampled_token_ids=sampled, prompt_logprobs_dict={},
                                prompt_token_id_logprobs_dict={})
        eo = sched.update_from_output(out, mro)
        newly = []
        for e in eo.values():
            for o in e.outputs:
                if o.finish_reason is not None:
                    fin_t[o.request_id] = now
                    newly.append(o.request_id)
        for _r in newly:
            done += 1
            if sent < n:
                send()

    ttft = np.array([first_t[r] - send_t[r] for r in fin_t])
    itl = np.concatenate([np.diff(tok_t[r]) for r in fin_t])
    tpot = np.array([(tok_t[r][-1] - first_t[r]) / (len(tok_t[r]) - 1) for r in fin_t])
    dur = max(fin_t.values()) - min(send_t.values())
    p = lambda a, q: float(np.percentile(a, q))
    return {
        "arm": arm, "policy": policy, "isl": isl, "osl": osl, "c": conc, "n": n,
        "duration_s": dur / 1e3, "tok_s": n * osl / (dur / 1e3),
        "ttft_p50": p(ttft, 50), "ttft_p90": p(ttft, 90), "ttft_p99": p(ttft, 99),
        "tpot_p90": p(tpot, 90), "itl_p50": p(itl, 50), "itl_p99": p(itl, 99),
        "itl_max": float(itl.max()), "steps": kinds, "prefill_rows": prefill_rows_hist,
        "max_running": max_running,
    }


HC_NC = {"num_batched_tokens_buckets": [512, 1024, 2048, 4096, 8192, 8320],
         "num_seqs_buckets": [1, 2, 4, 8, 16, 32, 64, 128],
         "decode_context_length_buckets": [2048]}


def engine(arm: str, num_kv_blocks: int) -> EngineCfg:
    nc = dict(HC_NC)
    kw = {}
    if arm != "stock":
        nc.update({"mixed_batching": True, "mixed_chunk_buckets": [1024, 8192],
                   "mixed_segmented_variants": False})
    cfg = EngineCfg(max_num_seqs=128, max_num_batched_tokens=8320, max_model_len=9216,
                    block_size=32, num_kv_blocks=num_kv_blocks, model="Qwen/Qwen3-8B",
                    neuron_config=nc)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["stock", "fix1"])
    ap.add_argument("--cells", default="1024:512:16:64,1024:512:32:64,1024:512:64:128,"
                    "1024:512:128:256,8192:1024:1:64,8192:1024:4:64,8192:1024:8:64,"
                    "8192:1024:16:64,8192:1024:32:64")
    ap.add_argument("--policy", default="{}")
    ap.add_argument("--kv-blocks", type=int, default=12400)
    ap.add_argument("--out", default="-")
    a = ap.parse_args()
    policy = json.loads(a.policy)
    rows = []
    for cell in a.cells.split(","):
        isl, osl, c, n = map(int, cell.split(":"))
        cfg = engine(a.arm, a.kv_blocks)
        if a.arm != "stock":
            # the bench used chunked prefill with long_prefill_token_threshold 8192
            pass
        r = run(a.arm, cfg, isl, osl, c, n, policy)
        rows.append(r)
        print(json.dumps(r), flush=True)
    if a.out != "-":
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
