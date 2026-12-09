"""Turn an sgtrace hardware log (<pid>.jsonl + workload.json) into a lab TLA+ trace module.

Uses the lab's own write_trace. Drops requests not in the workload (the server's warmup request)
and log lines before the first workload arrival.

usage: python sg_trace_convert.py <lab_sglang_dir> <run_dir> <out_dir> <module_name>
"""
import json, sys, types
from pathlib import Path

lab, run_dir, out_dir, name = sys.argv[1:5]
src = (Path(lab) / "simlab/trace_export.py").read_text()
src = src.replace("from .harness import EngineCfg, run, run_overlap", "EngineCfg = run = run_overlap = None")
mod = types.ModuleType("te"); exec(compile(src, "trace_export.py", "exec"), mod.__dict__)

run_dir = Path(run_dir)
wl = json.loads((run_dir / "workload.json").read_text())
logs = sorted(run_dir.glob("*.jsonl"), key=lambda p: p.stat().st_size, reverse=True)
lines = [json.loads(l) for l in logs[0].read_text().splitlines() if l.strip()]
want = {s["rid"] for s in wl["specs"]}

def proj(st):
    d = {k: ({r: v for r, v in st[k].items() if r in want} if isinstance(st[k], dict) else st[k])
         for k in st}
    d["queue"] = [r for r in st["queue"] if r in want]
    d["pending"] = [{k: ([r for r in v if r in want] if isinstance(v, list) else v) for k, v in b.items()}
                    for b in st.get("pending", [])]
    d.setdefault("mid", False)
    return d

first = next(i for i, l in enumerate(lines) if l["e"] == "arrive" and set(l["st"]["phase"]) & want)
extra = [r for l in lines[first:] for r, p in l["st"]["phase"].items() if r not in want and p != "done"]
rec = types.SimpleNamespace()
rec.events = [(l["e"], proj(l["st"])) for l in lines[first:]]
last = lines[-1]
order = sorted((r for r in last["ids"] if r in want), key=lambda r: last["ids"][r])
rec.ids = {r: k + 1 for k, r in enumerate(order)}
rec.overlap = any(l["e"] == "launch" for l in lines)   # logged by the overlap loop
full_chunks = {r: last["lc"][r] for r in order}
cfg = types.SimpleNamespace(**wl["cfg"])
specs = [types.SimpleNamespace(**s) for s in wl["specs"]]
out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
info = mod.write_trace(out, name, cfg, specs, rec, full_chunks, f"{wl['name']}: {wl['label']} (Trainium2 server)")
anomalies = sorted({a for l in lines for a in l.get("an", [])})
info.update(log=logs[0].name, raw_events=len(lines), skipped=first, non_workload_live=sorted(set(extra)),
            anomalies=anomalies[:5], status=wl["status"])
print(json.dumps(info))
