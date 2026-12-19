"""Drive the real vllm-neuron NeuronScheduler with synthetic workloads.

No model and no Neuron hardware: each step's SchedulerOutput goes to a fake
model runner that samples one dummy token for every request whose scheduled
work reaches the end of its known tokens. A step-time cost model turns each
step into milliseconds so TTFT / ITL / stalls come out in wall-clock terms.

The scheduling decisions are the real ones: NeuronScheduler.schedule() and
vLLM 0.32's Scheduler underneath it, with its KV block manager.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import logging
import random
from dataclasses import dataclass, field, asdict, replace

logging.disable(logging.WARNING)

from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.utils.hashing import sha256

import torch

from vllm_neuron.utils.bucket_utils import get_bucket_for_count
from vllm_neuron.vllm.core.scheduler import NeuronScheduler



# --------------------------------------------------------------------------- config


# the step-time model both labs share: <repo>/common/costmodel.py
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "common"))
from costmodel import CostModel  # noqa: E402
from models import DEFAULT_MODEL, resolve as resolve_model  # noqa: E402


@dataclass
class EngineCfg:
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 2048
    max_model_len: int = 8192
    long_prefill_token_threshold: int = 0  # mixed batching: at least the largest mixed chunk bucket
    block_size: int = 32
    num_kv_blocks: int = 4096              # KV pool size in blocks
    enable_prefix_caching: bool = False
    neuron_config: dict = field(default_factory=dict)  # e.g. num_seqs_buckets
    scheduler_cls: type = NeuronScheduler
    model: str = DEFAULT_MODEL             # HF id; only its config.json is fetched (common/models.py)




@dataclass
class ReqSpec:
    rid: str
    arrival_ms: float
    prompt_len: int
    output_len: int
    prefix_id: int | None = None   # requests sharing a prefix_id share the prompt prefix
    prefix_len: int = 0


# --------------------------------------------------------------------------- engine


def _kv_cache_config(cfg: EngineCfg) -> KVCacheConfig:
    spec = FullAttentionSpec(
        block_size=cfg.block_size, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
    )
    return KVCacheConfig(
        num_blocks=cfg.num_kv_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["layer.0"], kv_cache_spec=spec)],
    )


def build_scheduler(cfg: EngineCfg):
    model_config = ModelConfig(
        model=str(resolve_model("vllm", cfg.model).config_dir),
        skip_tokenizer_init=True,
        max_model_len=cfg.max_model_len,
        dtype="bfloat16",
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=cfg.max_num_seqs,
        max_num_batched_tokens=cfg.max_num_batched_tokens,
        max_model_len=cfg.max_model_len,
        long_prefill_token_threshold=cfg.long_prefill_token_threshold,
        is_encoder_decoder=False,
        async_scheduling=False,
    )
    cache_config = CacheConfig(
        block_size=cfg.block_size,
        cache_dtype="auto",
        enable_prefix_caching=cfg.enable_prefix_caching,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        device_config=DeviceConfig("cpu"),
        additional_config={"neuron_config": dict(cfg.neuron_config)},
    )
    kv_config = _kv_cache_config(cfg)
    vllm_config.cache_config.num_gpu_blocks = cfg.num_kv_blocks
    return cfg.scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=cfg.block_size,
        log_stats=True,
    )


def _make_request(spec: ReqSpec, block_hasher, rng: random.Random) -> Request:
    if spec.prefix_id is not None and spec.prefix_len:
        prefix = [10_000 + spec.prefix_id] * spec.prefix_len
        tail = [rng.randrange(1, 100_000) for _ in range(spec.prompt_len - spec.prefix_len)]
        tokens = prefix + tail
    else:
        tokens = [rng.randrange(1, 100_000) for _ in range(spec.prompt_len)]
    params = SamplingParams(max_tokens=spec.output_len, ignore_eos=True, temperature=0.0)
    return Request(
        request_id=spec.rid,
        prompt_token_ids=tokens,
        sampling_params=params,
        pooling_params=None,
        arrival_time=spec.arrival_ms / 1e3,
        block_hasher=block_hasher,
    )


# --------------------------------------------------------------------------- run


@dataclass
class StepRecord:
    step: int
    t_start: float
    t_end: float
    kind: str                 # prefill | decode | mixed (chunk + decodes, mixed batching) | idle
    state: str
    req_ids: list
    actual_tokens: int
    padded_tokens: int        # prefill: bucket-padded tokens; decode: padded batch
    decode_batch: int
    decode_batch_padded: int
    waiting: int
    running: int
    running_decode: int       # decodes that exist but were not in this step
    stalled_decodes: int
    kv_used_blocks: int
    kv_total_blocks: int
    prefix_hit_tokens: int = 0
    detail: dict | None = None  # queue contents, first steps only


def run(cfg: EngineCfg, workload: list[ReqSpec], cost: CostModel | None = None,
        seed: int = 0, max_steps: int = 200_000, detail_steps: int = 400, observer=None,
        concurrency: int | None = None) -> dict:
    """observer(event, sched, info), if given, is called after each add_request ("arrive", the
    request id) and after each schedule() + update_from_output() ("prefill" / "decode" / "idle",
    a dict with the scheduled prefill and decode ids). trace_export.py uses it to log the
    abstract state.

    concurrency: closed loop, as `vllm bench serve --max-concurrency`: arrival times are ignored,
    and the next request is sent when fewer than `concurrency` are in flight."""
    cost = cost or CostModel()
    rng = random.Random(seed)
    sched = build_scheduler(cfg)
    init_none_hash(sha256)
    block_hasher = (
        get_request_block_hasher(cfg.block_size, sha256) if cfg.enable_prefix_caching else None
    )

    pending = sorted(workload, key=lambda r: r.arrival_ms)
    req_stats = {
        r.rid: {"rid": r.rid, "arrival": r.arrival_ms, "prompt": r.prompt_len,
                "output": r.output_len, "admitted": None, "first_token": None,
                "token_times": [], "finished": None, "prefill_steps": 0,
                "prefix_hit": 0}
        for r in workload
    }
    steps: list[StepRecord] = []
    now = 0.0
    i = 0
    total_blocks = cfg.num_kv_blocks
    pool = sched.kv_cache_manager.block_pool

    for step in range(max_steps):
        while i < len(pending) and (
                pending[i].arrival_ms <= now if concurrency is None
                else i - sum(st["finished"] is not None for st in req_stats.values()) < concurrency):
            if concurrency is not None:
                pending[i] = replace(pending[i], arrival_ms=now)
                req_stats[pending[i].rid]["arrival"] = now
            sched.add_request(_make_request(pending[i], block_hasher, rng))
            if observer is not None:
                observer("arrive", sched, pending[i].rid)
            i += 1
        if not sched.has_requests():
            if i >= len(pending):
                break
            now = pending[i].arrival_ms
            continue

        decodes_before = {
            r.request_id for r in sched.running if not sched._is_prefill_request(r)
        }
        out = sched.schedule()
        sched_tokens = dict(out.num_scheduled_tokens)
        padded = getattr(out, "num_scheduled_tokens_padded", {}) or {}

        new_ids = {nr.req_id: nr.num_computed_tokens for nr in out.scheduled_new_reqs}
        cached = out.scheduled_cached_reqs
        comp_before = dict(new_ids)
        if cached is not None:
            for k, rid in enumerate(cached.req_ids):
                comp_before[rid] = cached.num_computed_tokens[k]

        prefill_ids, decode_ids = [], []
        for rid, n in sched_tokens.items():
            req = sched.requests[rid]
            if comp_before.get(rid, 0) < sched._prefill_end(req):
                prefill_ids.append(rid)
            else:
                decode_ids.append(rid)
        for rid, c in new_ids.items():
            if req_stats[rid]["admitted"] is None:
                req_stats[rid]["admitted"] = now
                req_stats[rid]["prefix_hit"] = c
        if prefill_ids and decode_ids:
            # mixed batching (vllm-neuron mixed-fused-attn): one chunk next to every running decode
            kind = "mixed"
            rid = prefill_ids[0]
            actual = sum(sched_tokens[r] for r in prefill_ids)
            padded_tok = sum(padded.get(r, sched_tokens[r]) for r in prefill_ids)
            for r in prefill_ids:
                req_stats[r]["prefill_steps"] += 1
            dbatch = len(decode_ids)
            dpad = get_bucket_for_count(dbatch, sched.num_seqs_buckets)
            dt = cost.mixed_ms(actual, comp_before.get(rid, 0), dpad, cfg.max_model_len)
        elif prefill_ids:
            kind = "prefill"
            rid = prefill_ids[0]
            actual = sum(sched_tokens[r] for r in prefill_ids)
            padded_tok = sum(padded.get(r, sched_tokens[r]) for r in prefill_ids)
            ctx = comp_before.get(rid, 0)
            dt = cost.prefill_ms(actual, ctx)      # padding is free (common/costmodel.py)
            for r in prefill_ids:
                req_stats[r]["prefill_steps"] += 1
            dbatch = dpad = 0
        elif decode_ids:
            kind = "decode"
            actual = len(decode_ids)
            dbatch = len(decode_ids)
            dpad = get_bucket_for_count(dbatch, sched.num_seqs_buckets)
            padded_tok = dpad
            # vllm-neuron's decode graph reads max_model_len for every padded row (bench)
            dt = cost.decode_ms(dpad, cfg.max_model_len)
        else:
            kind = "idle"
            actual = padded_tok = dbatch = dpad = 0
            dt = cost.idle_ms

        stalled = len(decodes_before - set(decode_ids)) if kind != "decode" else len(
            decodes_before - set(decode_ids))
        used = total_blocks - pool.get_num_free_blocks()
        rec = StepRecord(
            step=step, t_start=now, t_end=now + dt, kind=kind, state=str(sched.state),
            req_ids=list(sched_tokens), actual_tokens=actual, padded_tokens=padded_tok,
            decode_batch=dbatch, decode_batch_padded=dpad,
            waiting=len(sched.waiting), running=len(sched.running),
            running_decode=len(decodes_before), stalled_decodes=stalled,
            kv_used_blocks=used, kv_total_blocks=total_blocks,
        )
        if step < detail_steps:
            rec.detail = {
                "waiting": [r.request_id for r in sched.waiting],
                "running": [r.request_id for r in sched.running],
                "hidden": sorted(decodes_before - set(sched_tokens)),
                "prefill": prefill_ids,
                "decode": decode_ids,
                "progress": {rid: [sched.requests[rid].num_computed_tokens,
                                   sched.requests[rid].num_prompt_tokens]
                             for rid in list(sched_tokens)},
                "padded": {rid: padded.get(rid, sched_tokens[rid]) for rid in prefill_ids},
            }
        steps.append(rec)
        now += dt

        # Fake model runner: sample a token for every request whose scheduled work
        # reached the end of its known tokens (decodes, and the last prefill chunk).
        req_ids, sampled = [], []
        for rid in sched_tokens:
            req = sched.requests[rid]
            req_ids.append(rid)
            if req.num_computed_tokens >= req.num_tokens:
                sampled.append([1000])
                req_stats[rid]["token_times"].append(now)
                if req_stats[rid]["first_token"] is None:
                    req_stats[rid]["first_token"] = now
            else:
                sampled.append([])
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: k for k, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
            prompt_logprobs_dict={},
            prompt_token_id_logprobs_dict={},
        )
        engine_outputs = sched.update_from_output(out, mro)
        for eo in engine_outputs.values():
            for o in eo.outputs:
                if o.finish_reason is not None:
                    req_stats[o.request_id]["finished"] = now
        if observer is not None:
            observer(kind, sched, {"prefill": prefill_ids, "decode": decode_ids,
                                   "finished": [r for r, st in req_stats.items() if st["finished"] is not None],
                                   "out": {r: len(st["token_times"]) for r, st in req_stats.items()}})

    return {
        "config": {k: (v.__name__ if isinstance(v, type) else v) for k, v in asdict(cfg).items()},
        "cost": asdict(cost),
        "buckets": {
            "num_batched_tokens_buckets": list(sched.num_batched_tokens_buckets),
            "num_seqs_buckets": list(sched.num_seqs_buckets),
        },
        "max_kv_concurrent": sched._max_kv_concurrent,
        "steps": [asdict(s) for s in steps],
        "requests": list(req_stats.values()),
    }
