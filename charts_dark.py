"""Dark-mode timeline of vanilla vs ragged (mixed-fused-attn) at the served config.

    (cd vllm && python -m simlab.reality results_reality)   # the sims, step times from the measured runs
    python charts_dark.py 8                                   # writes vllm/charts/reality_c8_dark.png

Needs matplotlib only.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).parent

# reference palette, dark steps (validated on #191919)
SURFACE, PAGE = "#191919", "#0b0b0b"
INK, INK2, GRID, AXIS = "#efefef", "#9c9c9c", "#303030", "#474747"
BLUE, ORANGE, VIOLET, YELLOW, QUEUED = "#338ced", "#e76624", "#9887ef", "#d28e05", "#383838"
STALL_MS = 500

plt.rcParams.update({
    "font.family": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": PAGE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "savefig.facecolor": PAGE, "figure.dpi": 200, "savefig.dpi": 200,
})


def stats(res: dict) -> dict:
    reqs = [r for r in res["requests"] if r["finished"] is not None]
    ttft = sorted(r["first_token"] - r["arrival"] for r in reqs)
    t0, t1 = min(r["arrival"] for r in reqs), max(r["finished"] for r in reqs)
    tok = sum(len(r["token_times"]) for r in reqs)
    longest = cur = 0.0
    for s in res["steps"]:
        if s["kind"] == "prefill" and s["running_decode"] > 0:
            cur += s["t_end"] - s["t_start"]
            longest = max(longest, cur)
        elif s["kind"] in ("decode", "mixed"):
            cur = 0.0
    k = (len(ttft) - 1) * 0.9
    p90 = ttft[int(k)] + (ttft[min(int(k) + 1, len(ttft) - 1)] - ttft[int(k)]) * (k - int(k))
    return {"ttft_p90": p90, "tok_s": tok / ((t1 - t0) / 1e3), "stall": longest, "end": t1}


def panel(fig, box, res: dict, title: str, t_max: float, meas: dict):
    x0, y0, w, h = box
    st = stats(res)
    # header: title left, three numbers right
    fig.text(x0, y0 + h + 0.012, title, fontsize=12.5, fontweight="bold", color=INK, va="bottom")
    # stall: a scheduler fact from the sim; TTFT and throughput: the measured run
    kpis = [("longest decode stall", f"{st['stall'] / 1e3:.1f} s" if st["stall"] else "none"),
            ("measured TTFT p90", f"{meas['p90_ttft_ms'] / 1e3:.2f} s"),
            ("measured output", f"{meas['output_throughput']:.0f} tok/s")]
    xr = x0 + w
    for label, val in reversed(kpis):
        t = fig.text(xr, y0 + h + 0.012, val, fontsize=12.5, fontweight="bold", color=INK, ha="right", va="bottom")
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(fig.transFigure.inverted())
        t2 = fig.text(bb.x0 - 0.004, y0 + h + 0.0135, label, fontsize=8.5, color=INK2, ha="right", va="bottom")
        bb2 = t2.get_window_extent().transformed(fig.transFigure.inverted())
        xr = bb2.x0 - 0.022

    ax_s = fig.add_axes((x0, y0 + h * 0.86, w, h * 0.09))
    ax_r = fig.add_axes((x0, y0, w, h * 0.82), sharex=ax_s)
    for ax in (ax_s, ax_r):
        ax.set_facecolor(SURFACE)
        bg = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.012", transform=ax.transAxes,
                            facecolor=SURFACE, edgecolor="none", zorder=-10, clip_on=False)
        ax.add_patch(bg)

    kinds = {"prefill": ORANGE, "decode": BLUE, "mixed": VIOLET}
    for kind, color in kinds.items():
        bars = [(s["t_start"] / 1e3, (s["t_end"] - s["t_start"]) / 1e3) for s in res["steps"] if s["kind"] == kind]
        ax_s.broken_barh(bars, (0.15, 0.7), color=color, lw=0)
    ax_s.set_ylim(0, 1)
    ax_s.set_yticks([])
    ax_s.spines["bottom"].set_visible(False)
    ax_s.tick_params(axis="x", length=0, labelbottom=False)
    ax_s.text(-0.006, 0.5, "steps", transform=ax_s.transAxes, ha="right", va="center", fontsize=8.5, color=INK2)

    reqs = sorted(res["requests"], key=lambda r: (r["arrival"], r["rid"]))
    n = len(reqs)
    segs = {QUEUED: [], ORANGE: [], BLUE: [], YELLOW: []}
    rows = {c: [] for c in segs}
    for i, r in enumerate(reqs):
        y = n - 1 - i

        def add(a, b, c):
            if a is not None and b is not None and b > a:
                segs[c].append((a / 1e3, (b - a) / 1e3))
                rows[c].append(y)

        add(r["arrival"], r["admitted"], QUEUED)
        add(r["admitted"], r["first_token"], ORANGE)
        add(r["first_token"], r["finished"], BLUE)
        tt = r["token_times"]
        for a, b in zip(tt, tt[1:]):
            if b - a >= STALL_MS:
                add(a, b, YELLOW)
    for c in segs:
        for y in sorted(set(rows[c])):
            ax_r.broken_barh([s for s, yy in zip(segs[c], rows[c]) if yy == y], (y - 0.32, 0.64), color=c, lw=0)
    ax_r.set_ylim(-1, n)
    ax_r.set_yticks([])
    ax_r.text(-0.006, 0.5, f"{n} requests", transform=ax_r.transAxes, ha="right", va="center", fontsize=8.5,
              color=INK2, rotation=90)
    ax_r.set_xlim(0, t_max / 1e3)
    ax_r.grid(axis="x", color=GRID, lw=0.7)
    ax_r.set_axisbelow(True)
    ax_r.spines["bottom"].set_color(AXIS)
    ax_r.tick_params(axis="x", length=0, pad=6)
    ax_s.set_xlim(0, t_max / 1e3)
    return ax_r


def legend(fig, y):
    items = [(QUEUED, "queued"), (ORANGE, "prefill / waiting for first token"), (BLUE, "decode / decoding"),
             (VIOLET, "mixed step: chunk + every decode"), (YELLOW, f"no token for {STALL_MS / 1000:g} s or more")]
    x = 0.07
    for c, label in items:
        fig.patches.append(FancyBboxPatch((x, y), 0.011, 0.011, boxstyle="round,pad=0,rounding_size=0.002",
                                          transform=fig.transFigure, facecolor=c, edgecolor="none"))
        t = fig.text(x + 0.016, y + 0.0055, label, fontsize=9, color=INK2, va="center")
        fig.canvas.draw()
        x = t.get_window_extent().transformed(fig.transFigure.inverted()).x1 + 0.03


def main(c: int = 8):
    d = ROOT / "vllm" / "results_reality"
    measured = json.loads((ROOT / "bench" / "vllm-mixed" / "measured.json").read_text())
    arms = [("vanilla", "Vanilla vllm-neuron 0.32", "vanilla32L_vn0.32.0.1.3.0_tp4lnc2"),
            ("ragged", "Ragged mixed batching", "ragged32Lc4096fs_ab44073_tp4lnc2")]
    runs = [(json.loads((d / f"{a}_c{c}.json").read_text()), label, measured[f"{key}_c{c}"])
            for a, label, key in arms]
    t_max = max(stats(r)["end"] for r, _, _ in runs) * 1.01
    fig = plt.figure(figsize=(12, 9.2))
    fig.text(0.07, 0.955, f"Same {8 * c} requests, two schedulers", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.07, 0.928, f"Hermes-3 8B · TP4 · 8192 in / 1024 out · concurrency {c} · real scheduler code, "
             "step times fitted to measured runs", fontsize=10, color=INK2)
    fig.text(0.07, 0.018, "Timelines: simulated. Stall: from the scheduler's decisions. TTFT p90 and output: "
             "the measured runs (bench/vllm-mixed/measured.json).", fontsize=8.5, color=INK2)
    legend(fig, 0.885)
    ax = None
    for j, (res, label, meas) in enumerate(runs):
        ax = panel(fig, (0.07, 0.52 - j * 0.43, 0.9, 0.31), res, label, t_max, meas)
    ax.set_xlabel("seconds", color=INK2, labelpad=6)
    out = ROOT / "vllm" / "charts" / f"reality_c{c}_dark.png"
    fig.savefig(out)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
