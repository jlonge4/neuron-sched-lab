"""Send one neuron-sched-lab sglang trace_suite workload to a running server, with the lab's rids
and the harness's token ids, then write the workload specs for the trace converter.

usage: python sg_trace_client.py <lab_sglang_dir> <trace_name> <variant_idx> <out.json> [--url URL]
"""
import argparse, asyncio, json, sys, time
import aiohttp

ap = argparse.ArgumentParser()
ap.add_argument("lab"); ap.add_argument("name"); ap.add_argument("variant", type=int); ap.add_argument("out")
ap.add_argument("--url", default="http://127.0.0.1:30000")
args = ap.parse_args()
sys.path.insert(0, args.lab)
from simlab.trace_export import trace_suite  # noqa: E402
from simlab.harness import _prompt  # noqa: E402

suite = {n: (d, wl, v) for n, d, wl, v in trace_suite()}
desc, wl, variants = suite[args.name]
v = variants[args.variant]
label, cfg = v[0], v[1]
wl = v[2] if len(v) > 2 else wl
prefixes = {}
reqs = sorted(wl, key=lambda s: s.arrival_ms)
ids = {s.rid: list(_prompt(s, prefixes)) for s in reqs}
done = {}


async def one(session, s, t0):
    d = s.arrival_ms / 1e3 - (time.perf_counter() - t0)
    if d > 0:
        await asyncio.sleep(d)
    body = {"rid": s.rid, "input_ids": ids[s.rid], "stream": False,
            "sampling_params": {"max_new_tokens": s.max_new_tokens or s.output_len, "ignore_eos": True,
                                "temperature": 0.0}}
    async with session.post(f"{args.url}/generate", json=body) as r:
        txt = await r.text()
        done[s.rid] = r.status if r.status != 200 else len(json.loads(txt).get("output_ids", []) or []) or "ok"
        if r.status != 200:
            print(f"[trace] {s.rid} HTTP {r.status}: {txt[:300]}", flush=True)


async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        t0 = time.perf_counter()
        await asyncio.gather(*(one(session, s, t0) for s in reqs))

asyncio.run(main())
json.dump({"name": args.name, "variant": args.variant, "label": label, "desc": desc,
           "cfg": cfg.__dict__, "specs": [{"rid": s.rid, "output_len": s.output_len, "prompt_len": s.prompt_len,
                                           "arrival_ms": s.arrival_ms} for s in reqs], "status": done},
          open(args.out, "w"))
print(f"[trace] {args.name}_{args.variant} ({label}) sent {len(reqs)}: {done}", flush=True)
