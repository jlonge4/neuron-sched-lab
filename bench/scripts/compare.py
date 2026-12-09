"""Compare hardware replays with the simulator, and the cost model with measured steps.

usage: python compare.py <lab_vllm_dir> <hw_dir> <sim_dir>
"""
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, sys.argv[1])
from simlab.metrics import summarize  # noqa: E402

hw_dir, sim_dir = sys.argv[2], sys.argv[3]
sim = {}
for e in json.load(open(os.path.join(sim_dir, "index.json"))):
    for v in e["variants"]:
        sim[v["id"]] = v["summary"]

KEYS = ["output_tok_per_s", "ttft_p50_ms", "ttft_p99_ms", "itl_p50_ms", "itl_p99_ms",
        "max_token_gap_max_ms", "longest_decode_stall_ms", "prefill_padding_waste", "max_running",
        "peak_kv_util"]
cal = defaultdict(list)
print("| scenario / variant | metric | sim | hw | hw/sim |")
print("|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(hw_dir, "*__*.json"))):
    vid = os.path.basename(f)[:-5]
    r = json.load(open(f))
    h = summarize(r)
    s = sim.get(vid, {})
    for k in KEYS:
        a, b = s.get(k), h.get(k)
        ratio = f"{b / a:.2f}" if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a else ""
        fa = f"{a:.3g}" if isinstance(a, float) else a
        fb = f"{b:.3g}" if isinstance(b, float) else b
        print(f"| {vid} {r['label']} | {k} | {fa} | {fb} | {ratio} |")
    print(f"| {vid} | buckets | {s.get('prefill_buckets')} | {h.get('prefill_buckets')} | |")
    for stp in r["steps"]:
        if stp["kind"] == "prefill":
            cal[("prefill", stp["padded_tokens"], min(stp["ctx"] // 4096, 8) * 4096)].append(stp)
        elif stp["kind"] == "decode":
            cal[("decode", stp["decode_batch_padded"], min(stp["ctx"] // 16384, 8) * 16384)].append(stp)

print("\n| kind | padded (tokens or batch) | ctx bin | n | measured p50 ms | model ms p50 | measured/model |")
print("|---|---|---|---|---|---|---|")
for key in sorted(cal):
    xs = cal[key]
    m = st.median(x["measured_ms"] for x in xs)
    p = st.median(x["predicted_ms"] for x in xs)
    print(f"| {key[0]} | {key[1]} | {key[2]} | {len(xs)} | {m:.1f} | {p:.1f} | {m / p:.2f} |")
