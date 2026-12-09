"""Drive SGLang's real scheduler, with sglang-neuron's scheduling hooks, on a CPU box.

What is real (SGLang at 43881a7, sglang-neuron at 4e24326):
  * Scheduler.get_next_batch_to_run, get_new_batch_prefill, _get_new_batch_prefill_raw,
    update_running_batch, _should_defer_prefill / _arm_prefill_decode_interval (the step policy)
  * PrefillAdder with the plugin's one-request-per-prefill and chunk-grid hooks (neuron_hooks.py)
  * SchedulePolicy, Req, ScheduleBatch (init_new, prepare_for_extend, prepare_for_decode,
    filter_batch, merge_batch, retraction), ReqToTokenPool, PagedTokenToKVPoolAllocator, RadixCache
  * SchedulerBatchResultProcessor.process_batch_result_prefill / _decode (finish checks, KV release,
    radix insertion)

What is not: the model forward (every request samples token 1000, never EOS; length decides the
finish), output streaming, metrics, and the Neuron graph runner. Step times come from CostModel,
using the bucket rules of sglang-neuron's BucketConfig (docs/design/runtime.md, "Buckets").
The Scheduler object is built with Scheduler.__new__ and only the attributes the step methods read;
features the lab does not exercise (LoRA, HiCache, PD, DP attention, speculative, grammar, mamba,
multimodal) are set to their off values.
"""

from __future__ import annotations

import math
import zlib
import os
from array import array
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


# --------------------------------------------------------------------------- config


# the step-time model both labs share: <repo>/common/costmodel.py
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "common"))
from costmodel import CostModel  # noqa: E402
from models import DEFAULT_MODEL, resolve as resolve_model, sglang_neuron_ladders  # noqa: E402


@dataclass
class EngineCfg:
    chunked_prefill_size: int = 2048          # --chunked-prefill-size (one of 512..8192)
    max_running_requests: int = 64            # --max-running-requests
    context_length: int = 8192                # --context-length
    max_total_tokens: int = 131072            # --max-total-tokens (KV pool tokens)
    page_size: int = 128                      # sglang-neuron PAGE_SIZE
    disable_radix_cache: bool = False
    schedule_policy: str = "fcfs"
    prefill_decode_interval: int = 0          # --prefill-decode-interval (upstream SGLang)
    prefill_decode_interval_min_bs: int = 0   # --prefill-decode-interval-min-bs
    max_prefill_tokens: int = 16384           # SGLang default
    schedule_conservativeness: float = 1.0    # --schedule-conservativeness (scales new_token_ratio)
    attn_tp_size: int = 4                     # 8B on one Trn2 chip: TP 4 at LNC 2
    prefill_token_counts: Optional[list] = None   # --cuda-graph-bs-prefill; None: every KV tile below the chunk
    prefill_ladder: Optional[bool] = None     # None: the model class's (False for GPT-OSS: whole chunks only)
    decode_context_ladder: Optional[bool] = None  # None: the model class's (Qwen3 / Qwen3-MoE / GLM-4 / DeepSeek-V2 set it)
    model: str = DEFAULT_MODEL                # HF id; only its config.json is fetched (common/models.py)

    def model_info(self):
        return resolve_model("sglang", self.model)

    def ladders(self):
        """prefill_ladder / decode_context_ladder: the explicit setting, else the model class's in sglang-neuron."""
        info = self.model_info()
        cls = sglang_neuron_ladders(_sglang_neuron_repo(), info.architecture)
        return (cls["prefill_ladder"] if self.prefill_ladder is None else self.prefill_ladder,
                cls["decode_context_ladder"] if self.decode_context_ladder is None else self.decode_context_ladder)

    def buckets(self):
        """sglang-neuron's own BucketConfig.build, with the decode batch sizes the platform defaults to
        (platform.default_decode_batch_sizes -> bucket_utils.batch_ladder)."""
        from sglang_neuron.model_executor.graph_runner import BucketConfig
        from sglang_neuron.utils.bucket_utils import batch_ladder

        return BucketConfig.build(
            block_size=self.page_size, max_model_len=self.context_length, attn_tp_size=self.attn_tp_size,
            max_running_requests=self.max_running_requests, chunked_prefill_size=self.chunked_prefill_size,
            prefill=True, decode_batch_sizes=batch_ladder(self.max_running_requests),
            prefill_token_counts=self.prefill_token_counts, prefill_ladder=self.ladders()[0],
            decode_context_ladder=self.ladders()[1])



_warned = set()


def _warn_once(msg):
    if msg not in _warned:
        _warned.add(msg)
        print(f"[simlab] warning: {msg}", file=_sys.stderr, flush=True)


def _sglang_neuron_repo():
    import sglang_neuron
    return _Path(sglang_neuron.__file__).resolve().parents[1]


@dataclass
class ReqSpec:
    rid: str
    arrival_ms: float
    prompt_len: int
    output_len: int
    prefix_id: Optional[int] = None
    prefix_len: int = 0
    max_new_tokens: Optional[int] = None   # what the client asks for; None = output_len


# --------------------------------------------------------------------------- stubs


class Off:
    """An off feature. Only the methods given exist; any other attribute raises, so a code path the lab
    does not model fails loudly instead of running against a silent fake."""

    def __init__(self, name: str, **methods):
        self._name = name
        for k, v in methods.items():
            object.__setattr__(self, k, v)

    def __getattr__(self, item):
        raise AttributeError(f"lab stub {self._name!r} has no {item!r}")

    def __bool__(self):
        return True


class Sink:
    """Metrics and output streaming: every call is accepted and does nothing."""

    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, item):
        if item.startswith(("num_", "forward_ct")):   # counters the processor bumps
            object.__setattr__(self, item, 0)
            return 0
        return _none


def _reporter_sink():
    sink = Sink("metrics_reporter")
    object.__setattr__(sink, "enable_metrics", False)
    return sink


def _passthrough(x, *a, **k):
    return x


def _none(*a, **k):
    return None


# --------------------------------------------------------------------------- build

_SGL = None


def _sglang():
    """Import SGLang lazily, after the server args for the first run are published."""
    global _SGL
    if _SGL is None:
        import torch
        from sglang.srt.managers import scheduler as sched_mod
        from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
        from sglang.srt.managers.schedule_policy import SchedulePolicy
        from sglang.srt.managers.scheduler_components.batch_result_processor import (
            SchedulerBatchResultProcessor,
        )
        from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import NewTokenRatioTracker
        from sglang.srt.managers.scheduler_components.running_reqs import RunningReqs
        from sglang.srt.managers.utils import GenerationBatchResult
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.radix_cache import RadixCache
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        _SGL = SimpleNamespace(**locals())
    return _SGL


def publish_args(cfg: EngineCfg):
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    sa = ServerArgs(
        model_path="dummy", device="cpu", page_size=cfg.page_size,
        chunked_prefill_size=cfg.chunked_prefill_size,
        max_running_requests=cfg.max_running_requests,
        max_prefill_tokens=cfg.max_prefill_tokens,
        context_length=cfg.context_length,
        schedule_policy=cfg.schedule_policy,
        schedule_conservativeness=cfg.schedule_conservativeness,
        disable_radix_cache=cfg.disable_radix_cache,
        prefill_decode_interval=cfg.prefill_decode_interval,
        prefill_decode_interval_min_bs=cfg.prefill_decode_interval_min_bs,
        disable_overlap_schedule=True,
    )
    set_global_server_args_for_scheduler(sa)
    from . import neuron_hooks

    return neuron_hooks.install()


def build_scheduler(cfg: EngineCfg):
    g = _sglang()
    torch = g.torch
    from sglang.srt.disaggregation.utils import DisaggregationMode

    rows = cfg.max_running_requests + 8
    rtp = g.ReqToTokenPool(size=rows, max_context_len=cfg.context_length + 256, device="cpu",
                           enable_memory_saver=False)
    alloc = g.PagedTokenToKVPoolAllocator(size=cfg.max_total_tokens, page_size=cfg.page_size,
                                          dtype=torch.bfloat16, device="cpu", kvcache=None, need_sort=False)
    tree = g.RadixCache(g.CacheInitParams(disable=cfg.disable_radix_cache, req_to_token_pool=rtp,
                                          token_to_kv_pool_allocator=alloc, page_size=cfg.page_size,
                                          chunked_prefill_size=cfg.chunked_prefill_size))

    S = g.sched_mod.Scheduler.__new__(g.sched_mod.Scheduler)
    info = cfg.model_info()
    if info.max_positions and cfg.context_length > info.max_positions:
        _warn_once(f"{cfg.model}: --context-length {cfg.context_length} is above its max_position_embeddings "
                   f"{info.max_positions}; a real launch refuses it without SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1")
    model_config = SimpleNamespace(vocab_size=info.vocab_size, is_encoder_decoder=False, is_multimodal=False,
                                   context_len=cfg.context_length, is_generation=True,
                                   hf_eos_token_id=None, self_opened_think_start_ids=None,
                                   think_end_ids=None)
    S.__dict__.update(
        page_size=cfg.page_size, logical_page_size=cfg.page_size, device="cpu",
        req_to_token_pool=rtp, token_to_kv_pool_allocator=alloc, tree_cache=tree,
        model_config=model_config,
        waiting_queue=[], running_batch=g.ScheduleBatch(reqs=[], batch_is_full=False),
        running_reqs=g.RunningReqs(), last_batch=None, result_queue=__import__("collections").deque(),
        chunked_req=None, _pending_chunked_abort_req=None, is_mixed_chunk=False,
        chunked_prefill_size=cfg.chunked_prefill_size,
        prefill_decode_interval=cfg.prefill_decode_interval, _prefill_decode_interval_remaining=0,
        prefill_decode_interval_min_bs=cfg.prefill_decode_interval_min_bs,
        max_prefill_tokens=cfg.max_prefill_tokens, max_running_requests=cfg.max_running_requests,
        policy=g.SchedulePolicy(cfg.schedule_policy, tree, False, False, False),
        new_token_ratio_tracker=g.NewTokenRatioTracker.from_config(),
        spec_algorithm=g.SpeculativeAlgorithm.NONE, enable_overlap=False,
        enable_skip_finishing_decode=False,
        dllm_config=None, enable_hisparse=False, hisparse_coordinator=None,
        enable_hierarchical_cache=False, enable_hicache_storage=False, enable_lmcache=False,
        enable_unified_cache_external_linker=False, enable_lora=False, lora_drainer=None,
        enable_priority_scheduling=False, enable_priority_preemption=False,
        priority_scheduling_preemption_threshold=10, is_hybrid_swa=False,
        disaggregation_mode=DisaggregationMode.NULL, disagg_prefill_bootstrap_queue=None,
        require_mlp_sync=False, prefill_delayer=None, min_free_slots_delayer=None,
        uocr_doc_hooks=None, dynamic_chunk_sizer=None, max_prefill_bs=0,
        truncation_align_size=None, processed_tokens_counter=0, forward_ct=0, max_queued_requests=None,
        scheduler_stage_metrics=None, enable_fpm=False, decode_offload_manager=None,
        grammar_manager=Off("grammar_manager", has_waiting_grammars=lambda: False),
        dp_attn_adapter=Off("dp_attn_adapter", maybe_prepare_mlp_sync_batch=_passthrough,
                            maybe_convert_decode_to_extend=_passthrough),
        ngram_embedding_manager=Off("ngram_embedding_manager", prepare_for_forward=_passthrough),
        invariant_checker=Off("invariant_checker", maybe_check_running_reqs=_none),
        load_inquirer=Off("load_inquirer", _get_num_pending_tokens=lambda **k: 0),
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(attn_backend=Off("attn_backend"),
                                                               prefill_aware_swa=False)),
        metrics_reporter=_reporter_sink(),
        beam_coordinator=Off("beam_coordinator", pending_member_rows=lambda b: 0),
    )
    # as Scheduler.__init__ does after reading the worker info (scheduler.py:1289)
    from sglang.srt.runtime_context import get_context, get_parallel
    if not get_parallel().pp_max_micro_batch_size:
        get_context().override("scheduler.pp_max_micro_batch_size_default",
                               pp_max_micro_batch_size=max(cfg.max_running_requests, 1))
    S.init_deterministic_inference_config()   # the chunk-grid hook sets truncation_align_size to the chunk
    return S


def _result_processor(S):
    g = _sglang()
    return g.SchedulerBatchResultProcessor(
        is_generation=True, disaggregation_mode=S.disaggregation_mode, enable_overlap=False,
        enable_overlap_mlx=False, model_config=S.model_config,
        token_to_kv_pool_allocator=S.token_to_kv_pool_allocator, tree_cache=S.tree_cache,
        hisparse_coordinator=None, req_to_token_pool=S.req_to_token_pool,
        kv_weight_version_tracker=None, decode_offload_manager=None,
        metrics_collector=Sink("metrics_collector"), metrics_reporter=Sink("metrics_reporter"),
        draft_worker=None, model_worker=Off("model_worker"),
        logprob_result_processor=Off("logprob_result_processor"),
        output_streamer=Sink("output_streamer"),
        beam_coordinator=S.beam_coordinator, abort_request=_none,
    )


# --------------------------------------------------------------------------- run

TOKEN = 1000
EOS = 2


def _fake_result(batch, targets: dict):
    """What the Neuron graph returns for the step: one sampled token per row (the processor ignores
    a middle chunk's token). A request samples EOS at its target length, so the finish is SGLang's
    own stop-token check; max_new_tokens stays what the client asked for."""
    g = _sglang()
    ids = [EOS if len(r.output_ids) + 1 >= targets[r.rid] else TOKEN for r in batch.reqs]
    return g.GenerationBatchResult(
        logits_output=None,
        next_token_ids=g.torch.tensor(ids, dtype=g.torch.int64),
        extend_input_len_per_req=[r.extend_len for r in batch.reqs] if batch.forward_mode.is_extend() else None,
        extend_logprob_start_len_per_req=None,
        can_run_cuda_graph=True,
    )


def _prompt(spec: ReqSpec, prefixes: dict) -> array:
    """Token ids: a shared prefix (per prefix_id) then unique tokens. Ids stay below the token
    the fake runner samples."""
    out = array("q")
    if spec.prefix_id is not None and spec.prefix_len:
        out.extend(prefixes.setdefault(spec.prefix_id,
                                       array("q", ((spec.prefix_id * 7919 + i) % 900 + 1 for i in range(spec.prefix_len)))))
    seed = zlib.crc32(spec.rid.encode()) & 0xFFFF
    out.extend(((seed + 31 * i) % 997 + 1 for i in range(spec.prompt_len - len(out))))
    return out


def run(cfg: EngineCfg, workload: list[ReqSpec], cost: CostModel | None = None,
        detail_steps: int = 400, max_steps: int = 200000, observer=None) -> dict:
    """observer(event, S, batch), if given, is called after each arrival ("arrive", the new Req),
    each step ("prefill" / "decode", the batch, after its result is processed) and each idle
    pass ("idle", None). trace_export.py uses it to log the abstract state."""
    cost = cost or CostModel()
    publish_args(cfg)
    g = _sglang()
    S = build_scheduler(cfg)
    proc = _result_processor(S)
    bc = cfg.buckets()
    pbuckets, bbuckets, cbuckets = bc.prefill_token_buckets, bc.num_seqs_buckets, bc.decode_contexts

    pending = sorted(workload, key=lambda s: s.arrival_ms)
    targets = {s.rid: s.output_len for s in workload}
    prefixes: dict = {}
    reqs: dict = {}
    token_times: dict = {s.rid: [] for s in workload}
    first_sched: dict = {}
    steps = []
    t = 0.0
    nxt = 0
    retractions = 0
    idle_passes = 0
    total_idle_passes = 0

    def admit_arrivals(now):
        nonlocal nxt
        while nxt < len(pending) and pending[nxt].arrival_ms <= now:
            sp = pending[nxt]
            params = g.SamplingParams(max_new_tokens=sp.max_new_tokens or sp.output_len)
            params.normalize(None)   # as the tokenizer manager does
            params.verify(S.model_config.vocab_size)
            r = g.Req(sp.rid, "", _prompt(sp, prefixes), params, eos_token_ids={EOS})
            reqs[sp.rid] = r
            S._add_request_to_queue(r)
            if observer is not None:
                observer("arrive", S, r)
            nxt += 1

    while len(steps) < max_steps:
        admit_arrivals(t)
        waiting_before = [r.rid for r in S.waiting_queue]
        running_before = [r.rid for r in S.running_reqs]   # requests decoding (prefill done)
        chunked_before = S.chunked_req.rid if S.chunked_req is not None else None
        remaining_before = S._prefill_decode_interval_remaining
        plan = S.get_next_batch_to_run(S.running_batch, S.last_batch)
        S.running_batch = plan.running_batch
        batch = plan.batch_to_run
        if batch is None:
            S.last_batch = None
            has_work = bool(S.waiting_queue) or not S.running_batch.is_empty() or S.chunked_req is not None
            if has_work:
                # an idle pass with work queued: --prefill-decode-interval deferring a prefill while
                # nothing decodes. The real loop just goes round again; no device step runs.
                idle_passes += 1
                total_idle_passes += 1
                if observer is not None:
                    observer("idle", S, None)
                if idle_passes > 10000:
                    raise RuntimeError(f"scheduler stuck: waiting={len(S.waiting_queue)} "
                                       f"running={S.running_batch.batch_size()} "
                                       f"kv_free={S.token_to_kv_pool_allocator.available_size()}")
                continue
            if observer is not None and S._prefill_decode_interval_remaining != remaining_before:
                observer("idle", S, None)   # an idle pass that changed scheduler state
            if nxt < len(pending):
                t = max(t, pending[nxt].arrival_ms)
                continue
            break
        idle_passes = 0
        S.forward_ct += 1
        S._join_launched_reqs(batch)
        if batch.forward_mode.is_extend():
            assert len(batch.reqs) == 1, "one request per prefill forward"
            r = batch.reqs[0]
            n = r.extend_len
            padded = bc.prefill_bucket(n)
            dur = cost.prefill_ms(n, r.prefix_len)      # padding is free (common/costmodel.py)
            kind = "prefill"
            actual, pad_tokens = n, padded
            hidden = [x for x in running_before if x != r.rid]
            first_sched.setdefault(r.rid, t)
            info = {"rid": r.rid, "prefix": r.prefix_len, "tokens": n, "bucket": padded,
                    "last_chunk": batch.contains_last_prefill_chunk}
        else:
            rows = batch.reqs
            bs = len(rows)
            pbs = bc.seqs_bucket(bs)
            lens = [len(r.origin_input_ids) + len(r.output_ids) for r in rows]
            longest = max(lens)
            ctx = bc.decode_context(longest)
            dur = cost.decode_ms(pbs, ctx)   # each padded row reads the graph's context bucket
            kind = "decode"
            actual, pad_tokens = bs, pbs
            hidden = []
            info = {"bs": bs, "bucket_bs": pbs, "ctx_bucket": ctx, "longest": longest,
                    "kv_read": pbs * ctx, "kv_needed": sum(lens)}
        res = _fake_result(batch, targets)
        t_end = t + dur
        out_before = {r.rid: len(r.output_ids) for r in batch.reqs}
        if batch.forward_mode.is_decode():
            proc.process_batch_result_decode(batch, res)
        else:
            proc.process_batch_result_prefill(batch, res)
        S.running_reqs.leave_finished()
        if observer is not None:
            observer(kind, S, batch)
        for r in batch.reqs:
            for _ in range(len(r.output_ids) - out_before[r.rid]):
                token_times[r.rid].append(t_end)
        S.last_batch = batch
        retracted = S.metrics_reporter.num_retracted_reqs
        S.metrics_reporter.num_retracted_reqs = 0
        retractions += retracted
        kv_used = cfg.max_total_tokens - S.token_to_kv_pool_allocator.available_size()
        rec = {"step": len(steps), "kind": kind, "t_start": t, "t_end": t_end,
               "actual_tokens": actual, "padded_tokens": pad_tokens,
               "waiting": len(S.waiting_queue), "running": len(S.running_reqs),
               "running_decode": len(running_before) if kind == "prefill" else actual,
               "decode_batch": actual if kind == "decode" else 0,
               "decode_batch_padded": pad_tokens if kind == "decode" else 0,
               "stalled_decodes": len(hidden), "kv_used_tokens": kv_used,
               "kv_total_tokens": cfg.max_total_tokens,
               "kv_evictable_tokens": S.tree_cache.evictable_size(),
               "kv_active_tokens": kv_used - S.tree_cache.evictable_size(),
               "decode_kv_read": info.get("kv_read", 0), "decode_kv_needed": info.get("kv_needed", 0),
               "ctx_bucket": info.get("ctx_bucket", 0), "retracted": retracted}
        if len(steps) < detail_steps:
            if kind == "prefill":
                r = batch.reqs[0]
                pre_ids, dec_ids = [r.rid], []
                progress = {r.rid: [info["prefix"] + info["tokens"], len(r.origin_input_ids)]}
                padded = {r.rid: info["bucket"]}
            else:
                pre_ids, dec_ids, progress, padded = [], [r.rid for r in batch.reqs], {}, {}
            running_after = [x.rid for x in S.running_reqs]
            if S.chunked_req is not None:
                running_after.append(S.chunked_req.rid)
            rec["detail"] = {"info": info, "prefill": pre_ids, "decode": dec_ids, "progress": progress,
                             "padded": padded, "hidden": hidden,
                             "waiting": [x.rid for x in S.waiting_queue][:200],
                             "running": running_after,
                             "chunked_before": chunked_before,
                             "chunked_after": S.chunked_req.rid if S.chunked_req is not None else None}
        steps.append(rec)
        t = t_end

    unfinished = [sp.rid for sp in workload if len(token_times[sp.rid]) != sp.output_len]
    if unfinished:
        raise RuntimeError(f"{len(unfinished)} requests did not finish with their output length: {unfinished[:5]}")
    out = []
    for sp in workload:
        tt = token_times[sp.rid]
        done = len(tt) >= sp.output_len
        out.append({"rid": sp.rid, "arrival": sp.arrival_ms, "prompt_len": sp.prompt_len,
                    "output_len": sp.output_len, "admitted": first_sched.get(sp.rid),
                    "first_token": tt[0] if tt else None, "finished": tt[-1] if done else None,
                    "token_times": tt, "prefix_len": sp.prefix_len})
    return {"config": {k: v for k, v in cfg.__dict__.items()},
            "buckets": {"prefill": pbuckets, "decode_bs": bbuckets, "decode_ctx": cbuckets},
            "steps": steps, "requests": out, "retractions": retractions,
            "idle_passes": total_idle_passes}


def run_overlap(cfg: EngineCfg, workload: list[ReqSpec], observer=None, max_passes: int = 200000) -> dict:
    """The overlap loop (Scheduler.event_loop_overlap, L2126), for trace validation: each pass plans and
    launches the next batch, then processes the previous batch's result from SGLang's own result_queue,
    with enable_skip_finishing_decode on. Time advances by each launched batch's cost-model step, and
    requests arrive at their arrival times; no per-step records are kept.

    observer(event, S, batch) is called after each arrival ("arrive"), launch ("launch"), result
    processed ("process", the processed batch), a pass that launched nothing while a result was queued
    ("plan"), and an idle pass with nothing queued that changed scheduler state ("idle")."""
    from collections import deque

    publish_args(cfg)
    g = _sglang()
    S = build_scheduler(cfg)
    proc = _result_processor(S)
    S.result_queue = deque()
    S.enable_skip_finishing_decode = True
    pending_specs = sorted(workload, key=lambda s: s.arrival_ms)
    targets = {s.rid: s.output_len for s in workload}
    sampled = {s.rid: 0 for s in workload}
    prefixes: dict = {}
    nxt = 0
    idle_run = 0
    t = 0.0
    cost = CostModel()
    bc = cfg.buckets()

    def note(event, obj=None):
        if observer is not None:
            observer(event, S, obj)

    def admit_all():
        nonlocal nxt
        while nxt < len(pending_specs) and pending_specs[nxt].arrival_ms <= t:
            sp = pending_specs[nxt]
            params = g.SamplingParams(max_new_tokens=sp.max_new_tokens or sp.output_len)
            params.normalize(None)
            params.verify(S.model_config.vocab_size)
            r = g.Req(sp.rid, "", _prompt(sp, prefixes), params, eos_token_ids={EOS})
            S._add_request_to_queue(r)
            note("arrive", r)
            nxt += 1

    def pop_and_process():
        b, res = S.result_queue.popleft()
        if b.forward_mode.is_decode():
            proc.process_batch_result_decode(b, res)
        else:
            proc.process_batch_result_prefill(b, res)
        S.running_reqs.leave_finished()
        note("process", b)

    for _ in range(max_passes):
        quiet = (not S.waiting_queue and S.running_batch.is_empty() and S.chunked_req is None
                 and not S.result_queue and S.last_batch is None)
        if quiet:
            if nxt >= len(pending_specs):
                break
            t = max(t, pending_specs[nxt].arrival_ms)
        admit_all()
        remaining_before = S._prefill_decode_interval_remaining
        plan = S.get_next_batch_to_run(S.running_batch, S.last_batch)
        S.running_batch = plan.running_batch
        batch = plan.batch_to_run
        disable = S.is_disable_overlap_for_batch(batch, S.last_batch)
        if disable:
            pop_and_process()
        if batch:
            S.forward_ct += 1
            S._join_launched_reqs(batch)
            ids = []
            for r in batch.reqs:
                if batch.forward_mode.is_decode() or r is not batch.chunked_req:
                    sampled[r.rid] += 1      # this forward samples a token for r
                ids.append(EOS if sampled[r.rid] >= targets[r.rid] else TOKEN)
            res = g.GenerationBatchResult(
                logits_output=None, next_token_ids=g.torch.tensor(ids, dtype=g.torch.int64),
                extend_input_len_per_req=[r.extend_len for r in batch.reqs] if batch.forward_mode.is_extend() else None,
                extend_logprob_start_len_per_req=None, can_run_cuda_graph=True)
            if batch.forward_mode.is_extend():
                r0 = batch.reqs[0]
                t += cost.prefill_ms(r0.extend_len, r0.prefix_len)
            else:
                pbs = bc.seqs_bucket(len(batch.reqs))
                longest = max(len(r.origin_input_ids) + len(r.output_ids) for r in batch.reqs)
                t += cost.decode_ms(pbs, bc.decode_context(longest))
            S.result_queue.append((batch.copy(), res))
            note("launch", batch)
            idle_run = 0
        if S.last_batch is not None:
            if not disable:
                if batch is None:
                    note("plan")
                pop_and_process()
        elif batch is None:
            if S._prefill_decode_interval_remaining != remaining_before or S.waiting_queue \
                    or not S.running_batch.is_empty() or S.chunked_req is not None:
                note("idle")
                idle_run += 1
                if idle_run > 10000:
                    raise RuntimeError("overlap loop stuck")
        S.last_batch = batch
    else:
        raise RuntimeError("overlap loop did not finish")

    short = [s.rid for s in workload if sampled[s.rid] < s.output_len]
    if short:
        raise RuntimeError(f"requests did not finish: {short[:5]}")
    return {"config": dict(cfg.__dict__), "retractions": 0, "idle_passes": 0}
