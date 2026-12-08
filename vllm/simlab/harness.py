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
from dataclasses import dataclass, field, asdict
from pathlib import Path

logging.disable(logging.WARNING)

from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.utils.hashing import sha256

import torch

from vllm_neuron.utils.bucket_utils import get_bucket_for_count
from vllm_neuron.vllm.core.scheduler import NeuronScheduler

MODEL_DIR = Path(__file__).resolve().parent.parent / "model_cfg"


# --------------------------------------------------------------------------- config


@dataclass
class EngineCfg:
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 2048
    max_model_len: int = 8192
    block_size: int = 32
    num_kv_blocks: int = 4096              # KV pool size in blocks
    enable_prefix_caching: bool = False
    neuron_config: dict = field(default_factory=dict)  # e.g. num_seqs_buckets
    scheduler_cls: type = NeuronScheduler


@dataclass
class CostModel:
    """Step time model (ms). Defaults: Llama-3-8B-class model, bf16, on one
    Trn2 chip. Assumed numbers for relative comparisons, not measurements."""

    params_b: float = 8.0           # billions of parameters
    peak_tflops: float = 667.0      # bf16 dense per chip (SemiAnalysis estimate)
    mfu_prefill: float = 0.45       # achieved fraction for prefill matmuls
    hbm_tbps: float = 2.9           # HBM bandwidth per chip
    kv_bytes_per_token: int = 131072  # 2 * 32 layers * 8 kv heads * 128 * 2 B
    step_overhead_ms: float = 1.5   # launch / host overhead per step

    def prefill_ms(self, padded_tokens: int, ctx_before: int) -> float:
        flops = 2 * self.params_b * 1e9 * padded_tokens
        # attention over prior context + causal half of the chunk
        attn = 4 * 4096 * 32 * padded_tokens * (ctx_before + padded_tokens / 2)
        t = (flops + attn) / (self.peak_tflops * 1e12 * self.mfu_prefill)
        return self.step_overhead_ms + t * 1e3

    def decode_ms(self, padded_batch: int, total_ctx_tokens: int) -> float:
        weight_bytes = self.params_b * 1e9 * 2
        kv_bytes = total_ctx_tokens * self.kv_bytes_per_token
        mem = (weight_bytes + kv_bytes) / (self.hbm_tbps * 1e12)
        flops = 2 * self.params_b * 1e9 * padded_batch
        comp = flops / (self.peak_tflops * 1e12 * 0.3)
        return self.step_overhead_ms + max(mem, comp) * 1e3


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
        model=str(MODEL_DIR),
        skip_tokenizer_init=True,
        max_model_len=cfg.max_model_len,
        dtype="bfloat16",
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=cfg.max_num_seqs,
        max_num_batched_tokens=cfg.max_num_batched_tokens,
        max_model_len=cfg.max_model_len,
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
    sched = cfg.scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=cfg.block_size,
        log_stats=True,
    )
    return sched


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
    kind: str                 # prefill | decode | idle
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
        seed: int = 0, max_steps: int = 200_000, detail_steps: int = 400, observer=None) -> dict:
    """observer(event, sched, info), if given, is called after each add_request ("arrive", the
    request id) and after each schedule() + update_from_output() ("prefill" / "decode" / "idle",
    a dict with the scheduled prefill and decode ids). trace_export.py uses it to log the
    abstract state."""
    cost = cost or CostModel()
    rng = random.Random(seed)
    sched = build_scheduler(cfg)
    init_none_hash(sha256)
    block_hasher = (
        get_request_block_hasher(cfg.block_size, sha256) if cfg.enable_prefix_caching else None
    )

    pending = sorted(workload, key=lambda r: r.arrival_ms)
    specs = {r.rid: r for r in workload}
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
        while i < len(pending) and pending[i].arrival_ms <= now:
            sched.add_request(_make_request(pending[i], block_hasher, rng))
            if observer is not None:
                observer("arrive", sched, pending[i].rid)
            i += 1
        if not sched.has_requests():
            if i >= len(pending):
                break
            now = pending[i].arrival_ms
            continue

        running_before = {r.request_id for r in sched.running}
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
        if prefill_ids:
            kind = "prefill"
            rid = prefill_ids[0]
            actual = sum(sched_tokens[r] for r in prefill_ids)
            padded_tok = sum(padded.get(r, sched_tokens[r]) for r in prefill_ids)
            ctx = comp_before.get(rid, 0)
            dt = cost.prefill_ms(padded_tok, ctx)
            for r in prefill_ids:
                req_stats[r]["prefill_steps"] += 1
            dbatch = dpad = 0
        elif decode_ids:
            kind = "decode"
            actual = len(decode_ids)
            dbatch = len(decode_ids)
            dpad = get_bucket_for_count(dbatch, sched.num_seqs_buckets)
            padded_tok = dpad
            ctx_total = sum(sched.requests[r].num_computed_tokens for r in decode_ids)
            dt = cost.decode_ms(dpad, ctx_total)
        else:
            kind = "idle"
            actual = padded_tok = dbatch = dpad = 0
            dt = cost.step_overhead_ms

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
