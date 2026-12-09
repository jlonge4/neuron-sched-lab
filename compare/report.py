"""Join compare/results/{vllm,sglang}.json into compare/results.md and compare/stall_steps.png.

    python compare/report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
STACKS = ["vllm-neuron", "sglang-neuron", "sglang-neuron, interval 1"]
COLORS = {"vllm-neuron": "#257de0", "sglang-neuron": "#f47230", "sglang-neuron, interval 1": "#2e9e5b"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load():
    runs = []
    for lab in ("vllm", "sglang"):
        runs += json.loads((HERE / "results" / f"{lab}.json").read_text())["runs"]
    by = {(r["workload"], r["stack"]): r for r in runs}
    workloads = list(dict.fromkeys(r["workload"] for r in runs))
    return by, workloads


def table(by, workloads):
    lines = ["| Workload | Stack | Stall (steps) | Stall (s) | Out tok/s | TTFT p50 | TTFT p99 | ITL p99 | Peak running |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for w in workloads:
        for st in STACKS:
            r = by.get((w, st))
            if not r:
                continue
            s = r["summary"]
            lines.append(f"| {w} | {st} | {s['longest_decode_stall_steps']} | {s['longest_decode_stall_ms']/1e3:.2f} "
                         f"| {s['output_tok_per_s']:.0f} | {s['ttft_p50_ms']/1e3:.2f} s | {s['ttft_p99_ms']/1e3:.2f} s "
                         f"| {s['itl_p99_ms']:.0f} ms | {s['max_running']} |")
    desc = "\n".join(f"- `{w}`: {by[(w, STACKS[0])]['description']}; context "
                     f"{by[(w, STACKS[0])]['settings']['context']:,}, KV pool "
                     f"{by[(w, STACKS[0])]['settings']['kv_tokens']:,} tokens" for w in workloads)
    return desc + "\n\n" + "\n".join(lines) + "\n"


def chart(by, workloads):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    width = 0.26
    for i, st in enumerate(STACKS):
        xs, ys = [], []
        for j, w in enumerate(workloads):
            r = by.get((w, st))
            if r:
                xs.append(j + (i - 1) * width)
                ys.append(r["summary"]["longest_decode_stall_steps"])
        bars = ax.bar(xs, ys, width - 0.03, color=COLORS[st], label=st)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + 0.4, str(y), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(workloads)), [w.replace("_", " ") for w in workloads])
    ax.set_ylabel("longest decode stall (prefill steps)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Same workloads, matched configs: longest run of prefill steps with decodes waiting",
                 loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_ylim(0, max(r["summary"]["longest_decode_stall_steps"] for r in by.values()) * 1.15)
    fig.tight_layout()
    fig.savefig(HERE / "stall_steps.png")


def main():
    by, workloads = load()
    (HERE / "results.md").write_text(table(by, workloads))
    chart(by, workloads)
    print((HERE / "results.md").read_text())


if __name__ == "__main__":
    main()
