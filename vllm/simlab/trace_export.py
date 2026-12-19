"""Log runs of the real NeuronScheduler as TLA+ traces for tla/NeuronSchedTrace.tla.

Each event of a run (an add_request, or one schedule() + update_from_output() step) logs the
spec's variables, read from the scheduler's own queues and requests:

  phase[r]   absent (not yet added), waiting (in sched.waiting), prefill (in sched.running and
             _is_prefill_request), decode (in sched.running otherwise), done (finished)
  chunks[r]  prefill steps that scheduled r in its current prefill life
  life[r]    1, plus 1 per preemption (a preempted request prefills again)
  out[r]     output tokens sampled for r
  queue      sched.waiting, in order

Requests are numbered 1..N by arrival. NChunks (per life) and OutLen, the spec's per-request
inputs, come from the full run: the spec abstracts token counts, so it checks the scheduling
decisions, not the chunk sizing.

The configs set KvRefusal = FALSE: no run here was refused a prefill or preempted for KV (the
_max_kv_concurrent cap keeps worst-case demand within the pool), so the spec's KV actions stay
off and any such step would fail the check.

    python -m simlab.trace_export ../tla/traces            # every scenario
    python -m simlab.trace_export ../tla/traces burst      # one scenario
"""

from __future__ import annotations

import sys
from pathlib import Path

from .harness import run

MAX_EVENTS = 800


class Recorder:
    def __init__(self):
        self.ids: dict = {}
        self.chunks: dict = {}
        self.life: dict = {}
        self.life_chunks: dict = {}
        self.events: list = []
        self.anomalies: list = []
        self.prev = None

    def state(self, sched, finished, out):
        waiting = [r.request_id for r in sched.waiting]
        wset = set(waiting)
        phase = {}
        for rid in self.ids:
            if rid in finished:
                p = "done"
            elif rid in wset:
                p = "waiting"
            else:
                req = next((r for r in sched.running if r.request_id == rid), None)
                if req is None:
                    p = "unknown"
                    self.anomalies.append(f"{rid} is in no queue")
                else:
                    p = "prefill" if sched._is_prefill_request(req) else "decode"
            phase[rid] = p
        return {"phase": phase, "chunks": dict(self.chunks), "life": dict(self.life),
                "out": {rid: out.get(rid, 0) for rid in self.ids}, "queue": waiting}

    def _log(self, event, st):
        self.prev = st
        if len(self.events) < MAX_EVENTS:
            self.events.append((event, st))

    def __call__(self, event, sched, info):
        if event == "arrive":
            self.ids[info] = len(self.ids) + 1
            self.chunks[info] = 0
            self.life[info] = 1
            self.life_chunks[info] = [0]
            prev = self.prev or {"phase": {}, "chunks": {}, "life": {}, "out": {}, "queue": []}
            st = {k: (dict(v) if isinstance(v, dict) else list(v)) for k, v in prev.items()}
            st["phase"][info] = "waiting"
            st["chunks"][info] = 0
            st["life"][info] = 1
            st["out"][info] = 0
            st["queue"] = [r.request_id for r in sched.waiting]
            self._log("arrive", st)
            return
        finished, out = set(info["finished"]), info["out"]
        # a request that was running and is now waiting was preempted in this step
        prev = self.prev
        now_waiting = {r.request_id for r in sched.waiting}
        preempted = [rid for rid in self.ids
                     if prev and prev["phase"].get(rid) in ("prefill", "decode") and rid in now_waiting]
        for rid in preempted:
            self.life[rid] += 1
            self.chunks[rid] = 0
            self.life_chunks[rid].append(0)
            st = {k: (dict(v) if isinstance(v, dict) else list(v)) for k, v in self.prev.items()}
            st["phase"][rid] = "waiting"
            st["chunks"][rid] = 0
            st["life"][rid] = self.life[rid]
            st["queue"] = [rid] + st["queue"]
            self._log("preempt", st)
        for rid in info["prefill"]:
            self.chunks[rid] += 1
            self.life_chunks[rid][-1] += 1
        self._log(event, self.state(sched, finished, out))


def _tla_str_tuple(xs):
    return "<<" + ", ".join(f'"{x}"' for x in xs) + ">>"


def _tla_int_tuple(xs):
    return "<<" + ", ".join(str(int(x)) for x in xs) + ">>"


def write_trace(out_dir: Path, name: str, cfg, workload, rec: Recorder, kv_cap: int, desc: str,
                base: str = "NeuronSchedTrace") -> dict:
    logged = set()
    for _, st in rec.events:
        logged |= set(st["phase"])
    order = [rid for rid, _ in sorted(rec.ids.items(), key=lambda kv: kv[1]) if rid in logged]
    num = {rid: k + 1 for k, rid in enumerate(order)}
    specs = {s.rid: s for s in workload}

    def entry(st):
        ph = [st["phase"].get(rid, "absent") for rid in order]
        ch = [st["chunks"].get(rid, 0) for rid in order]
        ou = [st["out"].get(rid, 0) for rid in order]
        lf = [st["life"].get(rid, 1) for rid in order]
        q = [num[rid] for rid in st["queue"] if rid in num]
        return (f'[phase |-> {_tla_str_tuple(ph)}, chunks |-> {_tla_int_tuple(ch)}, '
                f'out |-> {_tla_int_tuple(ou)}, life |-> {_tla_int_tuple(lf)}, queue |-> {_tla_int_tuple(q)}]')

    init = {"phase": {}, "chunks": {}, "out": {}, "life": {}, "queue": []}
    lines = [entry(init)] + [entry(st) for _, st in rec.events]
    kinds = ["init"] + [e for e, _ in rec.events]
    mod = f"Trace_{name}"
    tla = (f"---- MODULE {mod} ----\n"
           f"(* {desc}\n   Generated by simlab/trace_export.py: {len(lines)} log entries, "
           f"{len(order)} requests. Events by line: see {mod}.events. *)\n"
           f"EXTENDS {base}\n\n"
           f"TrReq == 1..{len(order)}\n"
           f"TrNChunks == << {', '.join(_tla_int_tuple(rec.life_chunks[rid]) for rid in order)} >>\n"
           f"TrOutLen == {_tla_int_tuple(specs[rid].output_len for rid in order)}\n\n"
           f"Log == <<\n    " + ",\n    ".join(lines) + "\n>>\n====\n")
    (out_dir / f"{mod}.tla").write_text(tla)
    (out_dir / f"{mod}.events").write_text("\n".join(f"{j + 1} {k}" for j, k in enumerate(kinds)) + "\n")
    (out_dir / f"{mod}.cfg").write_text(
        f"CONSTANTS\n    Req <- TrReq\n    NChunks <- TrNChunks\n    OutLen <- TrOutLen\n"
        f"    MaxSeqs = {cfg.max_num_seqs}\n    KvCap = {kv_cap}\n    KvRefusal = FALSE\n"
        f"    StallBound = 1000000\n    TrLog <- Log\nINIT TraceInit\nNEXT TraceNext\n"
        f"INVARIANTS TypeOK QueueOK OnePrefill WithinCaps\n")
    return {"module": mod, "entries": len(lines), "requests": len(order)}


def _reqs(n, seed, gap_ms=0.0, prompt=(100, 1500), out=(2, 12), prefix_len=0, n_prefixes=0,
          tag="t", start_ms=0.0):
    """A small workload: n requests with explicit lengths, arriving gap_ms apart."""
    import random
    from .harness import ReqSpec
    rng = random.Random(seed)
    reqs = []
    for k in range(n):
        spec = ReqSpec(f"{tag}{k}", start_ms + k * gap_ms, rng.randint(*prompt), rng.randint(*out))
        if prefix_len:
            spec.prefix_id, spec.prefix_len = rng.randrange(n_prefixes), prefix_len
            spec.prompt_len = max(spec.prompt_len, prefix_len + 16)
        reqs.append(spec)
    return reqs


def trace_suite():
    """Small runs, each aimed at code paths of the step policy. Traces stay short (a few hundred
    events, at most 16 requests) so TLC replays each in seconds."""
    from dataclasses import replace
    from .harness import EngineCfg
    base = EngineCfg(max_num_seqs=4, max_num_batched_tokens=512, max_model_len=4096, num_kv_blocks=2048,
                     neuron_config={"num_batched_tokens_buckets": [128, 256, 512]})
    yield ("burst", "12 requests at once, 4 running at most, 512-token chunks", _reqs(12, 1), [("default", base)])
    yield ("arrivals", "16 requests arriving 40 ms apart", _reqs(16, 2, gap_ms=40), [("default", base)])
    yield ("long_prompt", "a 3,000-token prompt (6 chunks) among short ones",
           [*_reqs(3, 3, gap_ms=30, prompt=(100, 400), tag="a"),
            *_reqs(1, 4, prompt=(3000, 3000), tag="L", start_ms=95),
            *_reqs(4, 5, gap_ms=30, prompt=(100, 400), tag="b", start_ms=100)], [("default", base)])
    yield ("kv_cap", "a 256-block pool: _max_kv_concurrent = 2 binds before max_num_seqs = 4",
           _reqs(10, 6, gap_ms=10), [("default", replace(base, num_kv_blocks=256))])
    yield ("prefix_caching", "3 shared 512-token prefixes with prefix caching on",
           _reqs(12, 7, gap_ms=20, prompt=(600, 900), prefix_len=512, n_prefixes=3),
           [("default", replace(base, enable_prefix_caching=True))])
    yield ("one_token", "one-token outputs: the last prefill chunk finishes the request",
           _reqs(6, 8, gap_ms=50, out=(1, 1)), [("default", base)])
    # mixed batching (vllm-neuron branch mixed-fused-attn): checked against NeuronSchedMixed
    mixed = replace(base, long_prefill_token_threshold=512,
                    neuron_config={"num_batched_tokens_buckets": [128, 256, 512],
                                   "mixed_batching": True, "mixed_chunk_buckets": [256, 512]})
    yield ("mixed_burst", "mixed batching: 12 requests at once, 4 running at most", _reqs(12, 1),
           [("mixed", mixed)])
    yield ("mixed_arrivals", "mixed batching: 16 requests arriving 40 ms apart", _reqs(16, 2, gap_ms=40),
           [("mixed", mixed)])
    yield ("mixed_long_prompt", "mixed batching: a 3,000-token prompt among short ones",
           [*_reqs(3, 3, gap_ms=30, prompt=(100, 400), tag="a"),
            *_reqs(1, 4, prompt=(3000, 3000), tag="L", start_ms=95),
            *_reqs(4, 5, gap_ms=30, prompt=(100, 400), tag="b", start_ms=100)], [("mixed", mixed)])
    yield ("mixed_one_token", "mixed batching: one-token outputs", _reqs(6, 8, gap_ms=50, out=(1, 1)),
           [("mixed", mixed)])


def export(out_dir: Path, only: set) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for name, desc, wl, variants in trace_suite():
        if only and name not in only:
            continue
        for k, (label, cfg) in enumerate(variants):
            rec = Recorder()
            res = run(cfg, wl, observer=rec)
            info = write_trace(out_dir, f"{name}_{k}", cfg, wl, rec, res["max_kv_concurrent"], f"{name}: {label}",
                               base="NeuronSchedMixedTrace" if name.startswith("mixed") else "NeuronSchedTrace")
            kinds = [e for e, _ in rec.events]
            info.update(label=label, idle=kinds.count("idle"), preempt=kinds.count("preempt"),
                        anomalies=rec.anomalies[:5])
            report.append(info)
            print(f"{info['module']}: {info['entries']} entries, {info['requests']} requests, "
                  f"idle={info['idle']} preempt={info['preempt']} anomalies={len(rec.anomalies)}", flush=True)
    return report


if __name__ == "__main__":
    export(Path(sys.argv[1] if len(sys.argv) > 1 else "tla/traces"), set(sys.argv[2:]))
