"""Scheduling items from jlonge4/usmith-neuron#3 on the usmith policy sim.

    python usmith/sweep.py            # from the repo root; stdlib only
"""
from usmith_sim import Cost, closed_loop, open_loop, simulate, summarize

CALIBRATION = [  # usmith T033 build, `vllm bench serve` random 1024 / 256, median of 2 runs
    ("c=1", dict(reqs=lambda: closed_loop(50, 1024, 256), concurrency=1),
     "TPOT 8.68 ms, TTFT 69 ms, 108 tok/s"),
    ("c=8", dict(reqs=lambda: closed_loop(200, 1024, 256, 0.2, seed=1), concurrency=8),
     "TPOT 12.3 ms, TTFT 150 ms, 605 tok/s"),
]

WORKLOADS = {
    "bench c=8, 1024 / 256 (+-20%)": dict(reqs=lambda: closed_loop(200, 1024, 256, 0.2, seed=1), concurrency=8),
    "bench c=16, 1024 / 256 (+-20%)": dict(reqs=lambda: closed_loop(300, 1024, 256, 0.2, seed=1), concurrency=16),
    "short-prompt burst, 32 x ~150 in / 128 out": dict(reqs=lambda: closed_loop(32, 150, 128, 0.5, seed=2), concurrency=32),
    "chat, Poisson 4 req/s, ~150 in / ~128 out": dict(reqs=lambda: open_loop(4, 60, 150, 128, seed=3)),
    "chat, Poisson 2.5 req/s, ~800 in / ~200 out": dict(reqs=lambda: open_loop(2.5, 60, 800, 200, seed=4)),
}

VARIANTS = [  # (label, simulate kwargs, cost kwargs)
    ("today: 8 rows, 256 chunk", dict(chunk=256), dict()),
    ("256 budget, several prompts per step", dict(chunk=256, multi_prefill=True), dict()),
    ("128 chunk, per-token cost", dict(chunk=128), dict()),
    ("128 chunk, half-fixed cost", dict(chunk=128), dict(chunk_fixed_frac=0.5)),
    ("512 chunk, per-token cost", dict(chunk=512), dict()),
    ("512 chunk, half-fixed cost", dict(chunk=512), dict(chunk_fixed_frac=0.5)),
    ("16 rows (B=16 bucket), 256 chunk", dict(chunk=256, max_running=16), dict(decode_buckets=(1, 8, 16))),
]


def run(w, sim, cost):
    d, _ = simulate(w["reqs"](), cost=Cost(**cost), concurrency=w.get("concurrency"), **sim)
    return summarize(d)


def row(label, s):
    return (f"| {label} | {s['ttft_p50']:.0f} / {s['ttft_p90']:.0f} | {s['tpot_p50']:.1f} / {s['tpot_p90']:.1f} | "
            f"{s['itl_p99']:.0f} | {s['tok_s']:.0f} |")


HEADER = "| {} | TTFT p50 / p90 ms | TPOT p50 / p90 ms | ITL p99 ms | output tok/s |\n|---|---|---|---|---|"

if __name__ == "__main__":
    print("### Calibration (sim vs hardware)\n")
    print(HEADER.format("load"))
    for name, w, hw in CALIBRATION:
        print(row(f"{name} (hardware: {hw})", run(w, dict(chunk=256), dict())))
    for wname, w in WORKLOADS.items():
        print(f"\n### {wname}\n")
        print(HEADER.format("variant"))
        for label, sim, cost in VARIANTS:
            print(row(label, run(w, sim, cost)))
