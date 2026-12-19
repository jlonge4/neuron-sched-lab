"""Draw the README charts from each lab's scenario results.

    (cd vllm && python -m simlab.scenarios results)     # in each lab's environment
    (cd sglang && python -m simlab.scenarios results)
    python charts.py          # writes vllm/charts/*.png and sglang/charts/*.png

Needs matplotlib only.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).parent

# reference palette (light): categorical slots + text inks
BLUE, ORANGE, YELLOW = "#257de0", "#f47230", "#f2a600"
QUEUED = "#d0d0d0"
STALL_MS = 500   # a gap between two tokens of one request this long is drawn as a stall
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 150,
})


def view(res: dict) -> dict:
    """The parts of a harness result the charts draw: step start, duration and kind, and per
    request its arrival, admission, first and last token, and its token gaps over 2.5x its median."""
    kind = {"prefill": 0, "decode": 1, "idle": 2, "mixed": 3}
    steps = res["steps"]
    cols = {"t": [s["t_start"] for s in steps], "d": [s["t_end"] - s["t_start"] for s in steps],
            "k": [kind[s["kind"]] for s in steps]}
    reqs = []
    for r in res["requests"]:
        tt = r["token_times"]
        gaps = [b - a for a, b in zip(tt, tt[1:])]
        med = statistics.median(gaps) if gaps else 0
        reqs.append({"id": r["rid"], "arr": r["arrival"], "adm": r["admitted"], "ft": r["first_token"],
                     "fin": r["finished"],
                     "stalls": [[a, b] for a, b in zip(tt, tt[1:]) if med and b - a > 2.5 * med]})
    return {"steps": cols, "reqs": reqs}


def load(lab: str):
    data = ROOT / lab / "results"
    index = {e["name"]: e for e in json.loads((data / "index.json").read_text())}

    def run(name: str, k: int):
        return view(json.loads((data / f"{name}__{k}.json").read_text()))

    return index, run


# --------------------------------------------------------------------------- timelines


def timeline(ax_steps, ax_reqs, run: dict, title: str, t_max: float):
    S = run["steps"]
    bars = {k: [(t / 1e3, d / 1e3) for t, d, kk in zip(S["t"], S["d"], S["k"]) if kk == k] for k in (0, 1, 3)}
    ax_steps.broken_barh(bars[0], (0, 1), color=ORANGE, lw=0)
    ax_steps.broken_barh(bars[1], (0, 1), color=BLUE, lw=0)
    # mixed step: chunk (top half) and decodes (bottom half) in one step
    ax_steps.broken_barh(bars[3], (0.5, 0.5), color=ORANGE, lw=0)
    ax_steps.broken_barh(bars[3], (0, 0.5), color=BLUE, lw=0)
    ax_steps.set_ylim(0, 1)
    ax_steps.set_yticks([])
    ax_steps.set_title(title, loc="left")
    for side in ("left", "bottom"):
        ax_steps.spines[side].set_visible(False)
    ax_steps.tick_params(axis="x", length=0, labelbottom=False)

    reqs = sorted(run["reqs"], key=lambda r: (r["arr"], r["id"]))
    for i, r in enumerate(reqs):
        y = len(reqs) - 1 - i

        def seg(a, b, color):
            if a is not None and b is not None and b > a:
                ax_reqs.broken_barh([(a / 1e3, (b - a) / 1e3)], (y - 0.38, 0.76), color=color, lw=0)

        seg(r["arr"], r["adm"], QUEUED)
        seg(r["adm"], r["ft"], ORANGE)
        seg(r["ft"], r["fin"], BLUE)
        for a, b in r["stalls"]:
            if b - a >= STALL_MS:
                seg(a, b, YELLOW)
    ax_reqs.set_ylim(-1, len(reqs))
    ax_reqs.set_yticks([])
    ax_reqs.set_ylabel(f"{len(reqs)} requests")
    ax_reqs.set_xlim(0, t_max / 1e3)
    ax_reqs.grid(axis="x", color=GRID, lw=0.8)
    ax_reqs.set_axisbelow(True)
    ax_reqs.spines["left"].set_visible(False)
    ax_steps.set_xlim(0, t_max / 1e3)


def timelines(lab: str, name: str, variants: list, out: Path, heading: str, mixed: bool = False,
              runs: list | None = None, subtitle: str | None = None):
    if runs is None:
        index, run = load(lab)
        runs = [(run(name, k), label) for k, label in variants]
    t_max = max(max(r["fin"] or 0 for r in d["reqs"]) for d, _ in runs)
    fig = plt.figure(figsize=(10, 2.4 + 3.4 * len(runs)))
    gs = fig.add_gridspec(2 * len(runs), 1, height_ratios=[1, 9] * len(runs), hspace=0.32)
    ax = None
    for j, (d, label) in enumerate(runs):
        ax_s = fig.add_subplot(gs[2 * j])
        ax_r = fig.add_subplot(gs[2 * j + 1], sharex=ax_s)
        timeline(ax_s, ax_r, d, label, t_max)
        ax = ax_r
    ax.set_xlabel("time (s, cost model)" if subtitle is None else "time (s, step times from the measured runs)")
    fig.legend(handles=[Patch(color=ORANGE, label="prefill step / waiting for first token"),
                        Patch(color=BLUE, label="decode step / decoding"),
                        Patch(color=YELLOW, label=f"stall: no token for {STALL_MS / 1000:g} s or more"),
                        Patch(color=QUEUED, label="queued")]
               + ([Patch(facecolor=BLUE, edgecolor=ORANGE, hatch="////", lw=0,
                         label="mixed step: chunk (top half) + every decode (bottom half)")] if mixed else []),
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(heading, x=0.07, y=1 - 0.18 / fig.get_figheight(), ha="left", va="top",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.07, 1 - 0.62 / fig.get_figheight(), subtitle or ("top strip: what each scheduler step ran; "
             "rows: one request each, from arrival to last token"), fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.98, top=1 - 1.05 / fig.get_figheight(), bottom=1.1 / fig.get_figheight())
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- variant bars


def fmt_ms(v):
    return f"{v / 1e3:.2f} s" if v >= 1000 else f"{v:.0f} ms"


FMT = {"ms": fmt_ms, "int": lambda v: f"{v:,.0f}", "pct": lambda v: f"{v * 100:.0f}%"}


def bars(lab: str, panels: list, out: Path, heading: str):
    index, _ = load(lab)
    n = len(panels)
    heights = [len(index[p[0]]["variants"]) * 0.42 + 0.75 for p in panels]
    fig, axes = plt.subplots(n, 1, figsize=(9, sum(heights) + 0.7), gridspec_kw={"height_ratios": heights})
    for ax, (scen, metric, fmt, title, picks) in zip(axes.flat, panels):
        e = index[scen]
        vs = [e["variants"][k] for k in picks] if picks else e["variants"]
        labels = [v["label"] for v in vs][::-1]
        vals = [v["summary"][metric] for v in vs][::-1]
        ax.barh(range(len(vals)), vals, height=0.55, color=BLUE)
        ax.set_yticks(range(len(vals)), labels, fontsize=9, color=INK)
        top = max(vals)
        for y, v in enumerate(vals):
            ax.text(v + top * 0.015, y, FMT[fmt](v), va="center", fontsize=9, color=INK)
        ax.set_xlim(0, top * 1.22)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left")
    fig.suptitle(heading, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()), h_pad=1.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def reality(c: int = 8):
    """vanilla vs ragged (mixed-fused-attn) at the served config, from vllm/results_reality
    (python -m simlab.reality results_reality). Step times come from the measured runs."""
    d = ROOT / "vllm" / "results_reality"
    runs = [(view(json.loads((d / f"{arm}_c{c}.json").read_text())), label) for arm, label in
            (("vanilla", "vanilla vllm-neuron 0.32 (strict prefill priority)"),
             ("ragged", "ragged mixed batching (branch mixed-fused-attn, chunk 4096)"))]
    timelines("vllm", "", [], ROOT / f"vllm/charts/reality_c{c}_timeline.png",
              f"Hermes-3 8B, TP 4, 8192 in / 1024 out, concurrency {c}, {8 * c} requests",
              mixed=True, runs=runs,
              subtitle="the real scheduler at each served config; step times fitted to the measured runs "
                       "(bench/vllm-mixed); rows: one request each")


def main():
    timelines("sglang", "burst", [(0, "default"), (1, "--prefill-decode-interval 1")],
              ROOT / "sglang/charts/burst_timeline.png",
              "sglang-neuron: 48 requests at once")
    timelines("sglang", "long_prompt_chunking",
              [(0, "chunk 2048 (default policy)"), (2, "chunk 2048 + --prefill-decode-interval 1")],
              ROOT / "sglang/charts/long_prompt_timeline.png",
              "sglang-neuron: chat traffic plus a 24k-token document every 12th request")
    bars("sglang", [
        ("burst", "longest_decode_stall_ms", "ms", "Burst of 48: longest decode stall (ms; steps in the README)", None),
        ("long_prompt_chunking", "longest_decode_stall_ms", "ms", "24k documents: longest decode stall", None),
        ("decode_context", "output_tok_per_s", "int", "Same traffic: output tokens/s by --context-length", None),
        ("bucket_padding", "output_tok_per_s", "int", "Short chat prompts: output tokens/s by prefill graphs (padding is free)", None),
        ("max_new_tokens_reservation", "max_running", "int", "65k pool: peak running requests by client max_new_tokens", None),
        ("prefix_caching", "ttft_p50_ms", "ms", "Shared 3k prefixes: median TTFT", None),
    ], ROOT / "sglang/charts/findings.png", "sglang-neuron findings (shared cost model, common/costmodel.py)")

    timelines("vllm", "burst", [(0, "default"), (1, "max_num_seqs=8")],
              ROOT / "vllm/charts/burst_timeline.png", "vllm-neuron: 48 requests at once")
    timelines("vllm", "burst", [(0, "default (strict prefill priority)"), (2, "mixed batching (branch mixed-fused-attn)")],
              ROOT / "vllm/charts/burst_timeline_mixed.png", "vllm-neuron: 48 requests at once, mixed batching",
              mixed=True)
    timelines("vllm", "long_prompt_chunking", [(0, "max_num_batched_tokens=2048"), (2, "2048 + mixed batching")],
              ROOT / "vllm/charts/long_prompt_timeline_mixed.png",
              "vllm-neuron: chat plus a 24k-token document every 12th request, mixed batching", mixed=True)
    timelines("vllm", "long_prompt_chunking", [(0, "max_num_batched_tokens=2048"), (1, "max_num_batched_tokens=8192")],
              ROOT / "vllm/charts/long_prompt_timeline.png",
              "vllm-neuron: chat traffic plus a 24k-token document every 12th request")
    bars("vllm", [
        ("burst", "longest_decode_stall_ms", "ms", "Burst of 48: longest decode stall (ms; steps in the README)", None),
        ("long_prompt_chunking", "longest_decode_stall_ms", "ms", "24k documents: longest decode stall", None),
        ("bucket_padding", "output_tok_per_s", "int", "Short chat prompts: output tokens/s by prefill buckets (padding is free)", None),
        ("bucket_padding", "prefill_padding_waste", "pct", "Short chat prompts: share of prefill tokens that are padding", None),
        ("max_model_len_admission", "output_tok_per_s", "int", "Same KV pool: output tokens/s by max_model_len", None),
        ("prefix_caching", "ttft_p50_ms", "ms", "Shared 3k prefixes: median TTFT", None),
    ], ROOT / "vllm/charts/findings.png", "vllm-neuron findings (shared cost model, common/costmodel.py)")


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["reality"]:
        reality(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        main()
