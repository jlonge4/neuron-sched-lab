"""SGLang scheduler plugin: logs the TLA+ trace state of the live server's scheduler.

Active only when SG_TRACE_OUT is set. Every TP rank writes <SG_TRACE_OUT>/<pid>.jsonl; all ranks
run the same scheduler, so any one file is the trace. Recorder is neuron-sched-lab's
sglang/simlab/trace_export.Recorder, unchanged; the hooks call it at the points the lab harness does:
after _add_request_to_queue ("arrive"), after process_batch_result ("prefill"/"decode"; that
function ends with running_reqs.leave_finished(), as the harness step does), and after a
get_next_batch_to_run that returned no batch while work was queued or the interval counter moved ("idle").
"""
import json
import os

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


class FileRecorder(Recorder):
    def __init__(self, path, fcfs, overlap):
        super().__init__(fcfs=fcfs, overlap=overlap)
        self.f = open(path, "a", buffering=1)
        self.last_idle = None

    def _log(self, event, st):
        if len(self.events) >= MAX_EVENTS:
            return
        if event == "idle":
            key = json.dumps(st, sort_keys=True)
            if self.events and self.events[-1][0] == "idle" and key == self.last_idle:
                return   # the live loop spins; an unchanged idle pass repeats the same state
            self.last_idle = key
        self.events.append((event, st))
        self.f.write(json.dumps({"e": event, "st": st, "ids": self.ids, "lc": self.life_chunks,
                                 "an": self.anomalies[-3:]}) + "\n")


def _patch_scheduler(out):
    import functools
    from sglang.srt.managers import scheduler as M
    Sch = M.Scheduler
    orig_add, orig_proc, orig_next = Sch._add_request_to_queue, Sch.process_batch_result, Sch.get_next_batch_to_run
    orig_run = Sch.run_batch

    def rec(S):
        r = getattr(S, "_sgtrace_rec", None)
        if r is None:
            fcfs = str(getattr(S.server_args, "schedule_policy", "fcfs")) == "fcfs"
            # event_loop_overlap turns this on before its first pass; event_loop_normal leaves it off
            overlap = bool(getattr(S, "enable_skip_finishing_decode", False))
            r = S._sgtrace_rec = FileRecorder(os.path.join(out, f"{os.getpid()}.jsonl"), fcfs, overlap)
        return r

    def flush_launch(S):
        """Log a launch queued since the last hook. The overlap loop appends the launched batch to
        result_queue just after run_batch returns, so the launch is logged at the next hook: the start
        of the previous batch's process_batch_result (whose result_queue.popleft has just run; the
        Recorder keeps its own pending list), the next get_next_batch_to_run, or the next arrival.
        Nothing the abstract state holds changes in between."""
        b = S.__dict__.pop("_sgtrace_launched", None)
        if b is not None:
            rec(S)("launch", S, b)

    @functools.wraps(orig_add)
    def _add_request_to_queue(self, req, is_retracted=False):
        flush_launch(self)
        ret = orig_add(self, req, is_retracted)
        if not is_retracted and any(r is req for r in self.waiting_queue):
            rec(self)("arrive", self, req)
        return ret

    @functools.wraps(orig_proc)
    def process_batch_result(self, batch, result):
        flush_launch(self)
        ret = orig_proc(self, batch, result)
        fm = batch.forward_mode
        r = rec(self)
        if r.overlap:
            if fm.is_extend() or fm.is_decode():
                r("process", self, batch)
        elif fm.is_extend():
            r("prefill", self, batch)
        elif fm.is_decode():
            r("decode", self, batch)
        return ret

    @functools.wraps(orig_run)
    def run_batch(self, batch, *a, **k):
        ret = orig_run(self, batch, *a, **k)
        r = getattr(self, "_sgtrace_rec", None)
        if r is not None and r.overlap and (batch.forward_mode.is_extend() or batch.forward_mode.is_decode()):
            # event_loop_overlap appends (batch.copy(), result) to result_queue right after run_batch;
            # log the launch once it is queued, so pending matches result_queue
            self._sgtrace_launched = batch
        return ret

    @functools.wraps(orig_next)
    def get_next_batch_to_run(self, *a, **k):
        flush_launch(self)
        before = self._prefill_decode_interval_remaining
        plan = orig_next(self, *a, **k)
        r = getattr(self, "_sgtrace_rec", None)
        if r is not None and r.overlap and plan.batch_to_run is None and getattr(self, "result_queue", None):
            r("plan", self, None)   # nothing to launch; the queued result is processed next
        elif r is not None and plan.batch_to_run is None:
            rb = plan.running_batch
            has_work = bool(self.waiting_queue) or (rb is not None and not rb.is_empty()) or self.chunked_req is not None
            if has_work or self._prefill_decode_interval_remaining != before:
                r("idle", self, None)
        return plan

    Sch._add_request_to_queue = _add_request_to_queue
    Sch.process_batch_result = process_batch_result
    Sch.get_next_batch_to_run = get_next_batch_to_run
    Sch.run_batch = run_batch


def register():
    """Defers the scheduler patch until SGLang has applied every plugin's hooks (sglang-neuron
    checks and rewrites some Scheduler methods during its own registration), so these wrappers go
    on last and wrap whatever the platform installed."""
    out = os.environ.get("SG_TRACE_OUT")
    if not out:
        return
    os.makedirs(out, exist_ok=True)
    import sglang.srt.plugins as P
    reg = P.HookRegistry
    raw = reg.__dict__["apply_hooks"]
    bound = reg.apply_hooks
    done = []

    def after(*a, **k):
        ret = bound(*a, **k)
        if not done:
            done.append(1)
            _patch_scheduler(out)
        return ret

    reg.apply_hooks = classmethod(lambda cls, *a, **k: after(*a, **k)) if isinstance(raw, classmethod) else staticmethod(after)
