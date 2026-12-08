"""Log runs of the real scheduler as TLA+ traces for tla/SGLangNeuronSchedTrace.tla.

Each event of a run (an arrival, a prefill or decode step after its result is processed, or an
idle pass that changed scheduler state) logs the spec's variables, read from the scheduler's own
objects:

  phase[r]   absent (not yet arrived), waiting (in S.waiting_queue), prefill (S.chunked_req),
             decode (in S.running_reqs, not finished), done (req.finished())
  chunks[r]  prefill forwards that carried r in its current prefill life
  life[r]    1, plus 1 per retraction (a retracted request prefills again)
  out[r]     len(req.output_ids)
  queue      S.waiting_queue, in order. Under a policy other than fcfs the scheduler re-sorts the
             queue each pass, an order the spec does not model, so it is logged in arrival order.
  remaining  S._prefill_decode_interval_remaining
  pending    overlap loop: the launched batches whose results are not processed yet (result_queue),
             each as its kind, its requests, and the requests whose last chunk it carries
  mid        overlap loop: the pass has launched, or found nothing to launch, and processes the
             previous result next

Under the overlap loop (run_overlap) chunks count at launch, the scheduler's own view; the events are
"launch", "process", "plan" (nothing launched while a result is queued), "arrive" and "idle".

A pass of update_running_batch that retracts k requests is logged as k events, one per request
in retraction order; nothing else changes during a retraction, so each is an exact projection.

Requests are numbered 1..N by arrival. NChunks (per life) and OutLen, the spec's per-request
inputs, come from the full run: the spec abstracts token counts, so it checks the scheduling decisions, not
the chunk sizing. The exporter cross-checks NChunks against the chunk grid where it can.

    python -m simlab.trace_export ../tla/traces            # every trace below
    python -m simlab.trace_export ../tla/traces burst      # one scenario's traces
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

from .harness import EngineCfg, run, run_overlap

MAX_EVENTS = 800


class Recorder:
    def __init__(self, fcfs: bool = True, overlap: bool = False):
        self.fcfs = fcfs
        self.overlap = overlap
        self.pending: list = []      # overlap: launched, not processed: {kind, reqs, last}
        self.mid = False
        self.ids: dict = {}          # rid -> 1..N, by arrival
        self.reqs: dict = {}         # rid -> Req
        self.chunks: dict = {}
        self.life: dict = {}
        self.life_chunks: dict = {}  # rid -> [chunks of life 1, life 2, ...]
        self.wrapped = False
        self.events: list = []       # (event, state)
        self.anomalies: list = []

    def state(self, S):
        waiting = {r.rid for r in S.waiting_queue}
        running = {r.rid for r in S.running_reqs}
        chunked = S.chunked_req.rid if S.chunked_req is not None else None
        phase, out = {}, {}
        for rid, r in self.reqs.items():
            if r.finished():
                p = "done"
            elif rid == chunked:
                p = "prefill"
            elif rid in waiting:
                p = "waiting"
            elif rid in running:
                p = "decode"
            else:
                p = "unknown"
                self.anomalies.append(f"{rid} is in no queue")
            phase[rid] = p
            out[rid] = len(r.output_ids)
        queue = [r.rid for r in S.waiting_queue]
        if not self.fcfs:
            queue.sort(key=lambda rid: self.ids[rid])
        return {"phase": phase, "chunks": dict(self.chunks), "out": out, "life": dict(self.life),
                "queue": queue, "pending": [dict(b) for b in self.pending], "mid": self.mid,
                "remaining": int(S._prefill_decode_interval_remaining)}

    def _wrap(self, S):
        """Log each request update_running_batch retracts, as the scheduler leaves it."""
        original = S.update_running_batch

        def update_running_batch(batch):
            before = [r.rid for r in S.waiting_queue]
            ret = original(batch)
            after = [r.rid for r in S.waiting_queue]
            retracted = [rid for rid in after if rid not in before]
            if retracted:
                full = self.state(S)
                for k, rid in enumerate(retracted):
                    self.life_chunks[rid].append(0)
                    self.life[rid] += 1
                    self.chunks[rid] = 0
                    st = {key: (dict(v) if isinstance(v, dict) else v) for key, v in full.items()}
                    later = set(retracted[k + 1:])
                    st["queue"] = [x for x in full["queue"] if x not in later]
                    for x in later:
                        st["phase"][x] = "decode"
                        st["chunks"][x] = self.life_chunks[x][-1]
                        st["life"][x] = self.life[x]
                    st["chunks"][rid] = 0
                    st["life"][rid] = self.life[rid]
                    full["chunks"][rid] = 0
                    full["life"][rid] = self.life[rid]
                    self._log("retract", st)
            return ret

        S.update_running_batch = update_running_batch
        self.wrapped = True

    def _log(self, event, st):
        if len(self.events) < MAX_EVENTS:
            self.events.append((event, st))

    def __call__(self, event, S, obj):
        if not self.wrapped:
            self._wrap(S)
        if event == "arrive":
            self.ids[obj.rid] = len(self.ids) + 1
            self.reqs[obj.rid] = obj
            self.chunks[obj.rid] = 0
            self.life[obj.rid] = 1
            self.life_chunks[obj.rid] = [0]
        elif event == "prefill" and not self.overlap:
            for r in obj.reqs:
                self.chunks[r.rid] += 1
                self.life_chunks[r.rid][-1] += 1
        elif event == "launch":
            prefill = obj.forward_mode.is_extend()
            if prefill:
                for r in obj.reqs:
                    self.chunks[r.rid] += 1
                    self.life_chunks[r.rid][-1] += 1
            self.pending.append({"kind": "prefill" if prefill else "decode",
                                 "reqs": [r.rid for r in obj.reqs],
                                 "last": [r.rid for r in obj.reqs if prefill and r is not obj.chunked_req]})
            self.mid = len(self.pending) == 2
        elif event == "plan":
            self.mid = True
        elif event == "process":
            self.pending.pop(0)
            self.mid = False
        if self.overlap and event != "launch" and len(self.pending) != len(S.result_queue):
            self.anomalies.append(f"{event}: {len(self.pending)} pending, result_queue {len(S.result_queue)}")
        self._log(event, self.state(S))


def _tla_str_tuple(xs):
    return "<<" + ", ".join(f'"{x}"' for x in xs) + ">>"


def _tla_set(xs):
    return "{" + ", ".join(str(int(x)) for x in sorted(xs)) + "}"


def _tla_int_tuple(xs):
    return "<<" + ", ".join(str(int(x)) for x in xs) + ">>"


def write_trace(out_dir: Path, name: str, cfg: EngineCfg, workload, rec: Recorder, full_chunks: dict,
                desc: str) -> dict:
    # the requests that arrive within the logged prefix, numbered by arrival
    seen = [rid for rid, _ in sorted(rec.ids.items(), key=lambda kv: kv[1])]
    logged = set()
    for _, st in rec.events:
        logged |= {rid for rid, p in st["phase"].items()}
    order = [rid for rid in seen if rid in logged]
    num = {rid: k + 1 for k, rid in enumerate(order)}
    specs = {s.rid: s for s in workload}

    def entry(st):
        ph = [st["phase"].get(rid, "absent") for rid in order]
        ch = [st["chunks"].get(rid, 0) for rid in order]
        ou = [st["out"].get(rid, 0) for rid in order]
        lf = [st["life"].get(rid, 1) for rid in order]
        q = [num[rid] for rid in st["queue"]]
        pend = ", ".join(f'[kind |-> "{b["kind"]}", reqs |-> {_tla_set(num[x] for x in b["reqs"])}, '
                         f'last |-> {_tla_set(num[x] for x in b["last"])}]' for b in st.get("pending", []))
        return (f'[phase |-> {_tla_str_tuple(ph)}, chunks |-> {_tla_int_tuple(ch)}, '
                f'out |-> {_tla_int_tuple(ou)}, life |-> {_tla_int_tuple(lf)}, '
                f'queue |-> {_tla_int_tuple(q)}, remaining |-> {st["remaining"]}, '
                f'pending |-> <<{pend}>>, mid |-> {"TRUE" if st.get("mid") else "FALSE"}]')

    init = {"phase": {}, "chunks": {}, "out": {}, "life": {}, "queue": [], "remaining": 0,
            "pending": [], "mid": False}
    lines = [entry(init)] + [entry(st) for _, st in rec.events]
    kinds = ["init"] + [e for e, _ in rec.events]
    mod = f"Trace_{name}"
    body = ",\n    ".join(lines)
    tla = (f"---- MODULE {mod} ----\n"
           f"(* {desc}\n   Generated by simlab/trace_export.py: {len(lines)} log entries, "
           f"{len(order)} requests. Events by line: see {mod}.events. *)\n"
           f"EXTENDS SGLangNeuronSchedTrace\n\n"
           f"TrReq == 1..{len(order)}\n"
           f"TrNChunks == << {', '.join(_tla_int_tuple(full_chunks[rid]) for rid in order)} >>\n"
           f"TrOutLen == {_tla_int_tuple(specs[rid].output_len for rid in order)}\n\n"
           f"Log == <<\n    {body}\n>>\n====\n")
    (out_dir / f"{mod}.tla").write_text(tla)
    (out_dir / f"{mod}.events").write_text("\n".join(f"{j + 1} {k}" for j, k in enumerate(kinds)) + "\n")
    cfg_txt = (f"CONSTANTS\n    Req <- TrReq\n    NChunks <- TrNChunks\n    OutLen <- TrOutLen\n"
               f"    MaxRunning = {cfg.max_running_requests}\n    Interval = {cfg.prefill_decode_interval}\n"
               f"    MinBs = {cfg.prefill_decode_interval_min_bs}\n"
               f"    Fcfs = {'TRUE' if cfg.schedule_policy == 'fcfs' else 'FALSE'}\n    KvRefusal = TRUE\n"
               f"    Overlap = {'TRUE' if getattr(rec, 'overlap', False) else 'FALSE'}\n"
               f"    StallBound = 1000000\n"
               f"    TrLog <- Log\nINIT TraceInit\nNEXT TraceNext\n"
               f"INVARIANTS TypeOK QueueOK OneChunked WithinCap InFlight DecodeAfterPrefill\n")
    (out_dir / f"{mod}.cfg").write_text(cfg_txt)
    return {"module": mod, "entries": len(lines), "requests": len(order)}


def chunk_grid_mismatches(cfg: EngineCfg, workload, full_chunks: dict, rec: Recorder) -> list:
    """Without the radix cache every prompt runs ceil(len / chunk) prefill forwards (the chunk grid)."""
    if not cfg.disable_radix_cache:
        return []
    bad = []
    for s in workload:
        want = [math.ceil(s.prompt_len / cfg.chunked_prefill_size)]
        if s.rid in full_chunks and full_chunks[s.rid][:1] != want:
            bad.append(f"{s.rid}: {full_chunks[s.rid]} chunks, grid says {want}")
    return bad


def _reqs(n, seed, gap_ms=0.0, prompt=(100, 1500), out=(2, 12), prefix_len=0, n_prefixes=0,
          max_new=None, tag="t", start_ms=0.0):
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
        if max_new:
            spec.max_new_tokens = max_new
        reqs.append(spec)
    return reqs


def trace_suite():
    """Small runs, each aimed at code paths of the step policy. Traces stay short (a few hundred
    events, at most 16 requests) so TLC replays each in seconds."""
    base = EngineCfg(chunked_prefill_size=512, max_running_requests=4, context_length=4096,
                     max_total_tokens=65536)
    yield ("burst", "12 requests at once, 4 running at most, 512-token chunks",
           _reqs(12, 1), [("default", base)])
    yield ("arrivals", "16 requests arriving 40 ms apart",
           _reqs(16, 2, gap_ms=40), [("default", base)])
    yield ("long_prompt", "a 3,000-token prompt (6 chunks) among short ones",
           [*_reqs(3, 3, gap_ms=30, prompt=(100, 400), tag="a"),
            *_reqs(1, 4, prompt=(3000, 3000), tag="L", start_ms=95),
            *_reqs(4, 5, gap_ms=30, prompt=(100, 400), tag="b", start_ms=100)],
           [("default", base), ("--prefill-decode-interval 1", replace(base, prefill_decode_interval=1))])
    yield ("interval", "the interval, with and without min-bs, on a burst",
           _reqs(12, 6), [("--prefill-decode-interval 2", replace(base, prefill_decode_interval=2)),
                          ("interval 1, min-bs 3", replace(base, prefill_decode_interval=1,
                                                           prefill_decode_interval_min_bs=3))])
    yield ("idle_clear", "one-token outputs, interval 1, min-bs 1: a pass with nothing to run clears the interval",
           _reqs(6, 7, gap_ms=200, out=(1, 1)),
           [("interval 1, min-bs 1", replace(base, prefill_decode_interval=1, prefill_decode_interval_min_bs=1))])
    yield ("kv_budget", "a 4,096-token pool and clients asking for 2,048 new tokens: the budget refuses admissions",
           _reqs(10, 8, prompt=(300, 900), out=(4, 16), max_new=2048),
           [("default", replace(base, max_total_tokens=4096))])
    yield ("retraction", "--schedule-conservativeness 0.1 on a 2,560-token pool: admission over-commits "
           "and the pool fills while decoding",
           _reqs(8, 9, prompt=(300, 600), out=(120, 250)),
           [("conservativeness 0.1", replace(base, max_total_tokens=2560, schedule_conservativeness=0.1))])
    yield ("lpm", "4 shared prefixes under --schedule-policy lpm",
           _reqs(12, 10, gap_ms=20, prompt=(600, 900), prefix_len=512, n_prefixes=3),
           [("lpm", replace(base, schedule_policy="lpm"))])
    # the overlap loop (SGLang's default): run_overlap, logged with launch and process events
    yield ("burst_overlap", "12 requests at once under the overlap loop",
           _reqs(12, 1), [("default", base), ("--prefill-decode-interval 1", replace(base, prefill_decode_interval=1))])
    yield ("arrivals_overlap", "16 requests arriving 40 ms apart under the overlap loop",
           _reqs(16, 2, gap_ms=40), [("default", base)])
    yield ("long_prompt_overlap", "a 3,000-token prompt among short ones under the overlap loop",
           [*_reqs(3, 3, gap_ms=30, prompt=(100, 400), tag="a"),
            *_reqs(1, 4, prompt=(3000, 3000), tag="L", start_ms=95),
            *_reqs(4, 5, gap_ms=30, prompt=(100, 400), tag="b", start_ms=100)],
           [("default", base), ("--prefill-decode-interval 1", replace(base, prefill_decode_interval=1))])
    yield ("interval_overlap", "interval 2 with min-bs 3 under the overlap loop",
           _reqs(12, 6), [("interval 2, min-bs 3", replace(base, prefill_decode_interval=2,
                                                           prefill_decode_interval_min_bs=3))])
    yield ("short_outputs_overlap", "one- and two-token outputs: requests finish while their result is in flight",
           _reqs(8, 7, gap_ms=30, out=(1, 2)),
           [("interval 1, min-bs 1", replace(base, prefill_decode_interval=1, prefill_decode_interval_min_bs=1))])


def export(out_dir: Path, only: set) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for name, desc, wl, variants in trace_suite():
        if only and name not in only:
            continue
        for k, v in enumerate(variants):
            label, cfg = v[0], v[1]
            vwl = v[2] if len(v) > 2 else wl
            overlap = name.endswith("_overlap")
            rec = Recorder(fcfs=cfg.schedule_policy == "fcfs", overlap=overlap)
            res = (run_overlap if overlap else run)(cfg, vwl, observer=rec)
            full_chunks = {rid: list(v) for rid, v in rec.life_chunks.items()}
            info = write_trace(out_dir, f"{name}_{k}", cfg, vwl, rec, full_chunks, f"{name}: {label}")
            info.update(label=label, retractions=res["retractions"], idle_passes=res["idle_passes"],
                        anomalies=rec.anomalies[:5],
                        grid=chunk_grid_mismatches(replace(cfg), vwl, full_chunks, rec)[:5])
            report.append(info)
            print(f"{info['module']}: {info['entries']} entries, {info['requests']} requests, "
                  f"retractions={info['retractions']} idle={info['idle_passes']} "
                  f"anomalies={len(rec.anomalies)} grid_mismatch={len(info['grid'])}", flush=True)
    return report


if __name__ == "__main__":
    export(Path(sys.argv[1] if len(sys.argv) > 1 else "tla/traces"), set(sys.argv[2:]))
