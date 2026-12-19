"""Drive the real NeuronScheduler on random traces and write them for the Lean replay.

    PYTHONPATH=<vllm-neuron mixed-fused-attn worktree>:<neuron-sched-lab/vllm> \\
        python replay_real.py --cfg bench --seed 0 --out trace.txt
    .lake/build/bin/replay trace.txt

Only the scheduler is real; the model output is one token per finished prefill or decode.
Requests: random prompt and output lengths that fit max_model_len, random arrivals.
Synchronous scheduling, prefix caching off, KV pool large enough that allocation never
fails at the scheduler's KV admission cap.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from simlab.harness import EngineCfg, ReqSpec, _kv_cache_config, _make_request, resolve_model  # noqa: E402
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig  # noqa: E402
from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
from vllm.v1.structured_output import StructuredOutputManager  # noqa: E402
from vllm_neuron.vllm.core.scheduler import NeuronScheduler  # noqa: E402

# name: (budget, thr, block, chunk buckets, max_num_seqs, max_model_len, kv_blocks, max_prompt, max_out)
CFGS = {
    # README bench: 8192 budget, chunk bucket 4096, 64 seqs, 9495 blocks (KV cap 32 at 9216)
    "bench": (8192, 8192, 32, [4096], 64, 9216, 9495, 9000, 64),
    # small: two chunk buckets, threshold above the largest bucket
    "small": (1024, 768, 16, [256, 512], 8, 2048, 1024, 1900, 40),
    # unaligned budget and threshold: prefill-only chunks end inside a block
    "odd": (1000, 700, 32, [512], 6, 2048, 768, 1900, 30),
    # breaks Valid.room: 4 seqs, budget 130, bucket 128
    "room": (130, 130, 16, [128], 4, 1000, 256, 300, 50),
}


def build(name: str):
    budget, thr, bs, chunks, seqs, max_len, blocks, _, _ = CFGS[name]
    cfg = EngineCfg(max_num_seqs=seqs, max_num_batched_tokens=budget, max_model_len=max_len,
                    block_size=bs, num_kv_blocks=blocks, model="Qwen/Qwen3-8B",
                    neuron_config={"num_batched_tokens_buckets": [max(budget, max_len)],
                                   "num_seqs_buckets": [b for b in (1, 2, 4, 8, 16, 32) if b < seqs] + [seqs],
                                   "mixed_batching": True, "mixed_chunk_buckets": chunks})
    model_config = ModelConfig(model=str(resolve_model("vllm", cfg.model).config_dir),
                               skip_tokenizer_init=True, max_model_len=max_len, dtype="bfloat16")
    sc = SchedulerConfig(max_num_seqs=seqs, max_num_batched_tokens=max(budget, max_len),
                         max_model_len=max_len, is_encoder_decoder=False, async_scheduling=False,
                         enable_chunked_prefill=True, long_prefill_token_threshold=thr)
    vllm_config = VllmConfig(model_config=model_config, scheduler_config=sc,
                             cache_config=CacheConfig(block_size=bs, cache_dtype="auto",
                                                      enable_prefix_caching=False),
                             device_config=DeviceConfig("cpu"),
                             additional_config={"neuron_config": cfg.neuron_config})
    vllm_config.cache_config.num_gpu_blocks = blocks
    s = NeuronScheduler(vllm_config=vllm_config, kv_cache_config=_kv_cache_config(cfg),
                        structured_output_manager=StructuredOutputManager(vllm_config),
                        block_size=bs, log_stats=False)
    s.max_num_scheduled_tokens = budget  # vLLM's config check wants budget >= max_model_len
    max_run = min(s.max_num_active_reqs, s._max_kv_concurrent)
    return s, f"C {budget} {thr} {bs} {chunks[-1]} {max_run} {max_len}"


def run(name: str, seed: int, steps: int, out_path: str) -> str:
    sched, cline = build(name)
    _, _, _, _, _, max_len, _, max_prompt, max_out = CFGS[name]
    rng = random.Random(seed)
    lines = [cline]
    nid = 0
    status = "ok"
    for _ in range(steps):
        for _ in range(rng.choice([0, 0, 0, 1, 1, 2])):
            p = rng.randint(1, max_prompt)
            o = rng.randint(1, min(max_out, max_len - p))
            sched.add_request(_make_request(ReqSpec(f"{nid}", 0.0, p, o), None, rng))
            lines.append(f"A {nid} {p} {o}")
            nid += 1
        if not sched.has_requests():
            continue
        try:
            out = sched.schedule()
        except RuntimeError as e:
            status = f"real scheduler raised: {str(e).splitlines()[0][:160]}"
            break
        before = {nr.req_id: nr.num_computed_tokens for nr in out.scheduled_new_reqs}
        cr = out.scheduled_cached_reqs
        for k, rid in enumerate(cr.req_ids):
            before[rid] = cr.num_computed_tokens[k]
        rows = list(out.num_scheduled_tokens.items())
        lines.append(f"S {len(rows)}")
        lines += [f"R {rid} {before[rid]} {n}" for rid, n in rows]
        ids, sampled = [], []
        for rid in out.num_scheduled_tokens:
            req = sched.requests[rid]
            ids.append(rid)
            sampled.append([7] if req.num_computed_tokens >= req.num_tokens else [])
        sched.update_from_output(out, ModelRunnerOutput(
            req_ids=ids, req_id_to_index={r: k for k, r in enumerate(ids)},
            sampled_token_ids=sampled, prompt_logprobs_dict={},
            prompt_token_id_logprobs_dict={}))
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return status


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="bench", choices=list(CFGS))
    ap.add_argument("--seeds", type=int, default=1, help="seeds 0..N-1, one trace each")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out", default="trace", help="writes OUT.SEED.txt")
    a = ap.parse_args()
    for seed in range(a.seeds):
        print(f"{a.cfg} seed {seed}: {run(a.cfg, seed, a.steps, f'{a.out}.{seed}.txt')}")
