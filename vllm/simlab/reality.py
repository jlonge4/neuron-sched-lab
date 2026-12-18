"""The served configs of the vllm-neuron mixed-fused-attn benchmark, simulated and compared with
the measured runs.

Hermes-3-Llama-3.1-8B, trn2, TP 4, LNC 2, bf16, block 32, random 8192-token prompts and 1024
output tokens (ignore_eos), closed loop at concurrency C with 8 x C prompts, as in the bench.
Each config below is the one the server ran (from its log). The measured numbers are p90 from
the bench JSONs, kept in ../bench/vllm-mixed/measured.json.

    python -m simlab.reality results_reality      # runs every config, prints sim vs measured
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dataclasses import dataclass, field

from .harness import EngineCfg, ReqSpec, run
from .metrics import _pct


@dataclass(frozen=True)
class MeasuredCost:
    """Step times from this campaign's measured runs, not the shared illustrative model.

    * decode: the arm's median ITL at each concurrency (a decode step at that batch bucket),
      linear between measured buckets;
    * prefill: 27.6 ms per step (shared fit) plus 0.0445 ms per real token, from the lone-prompt
      TTFT at concurrency 1: one 8192-token step 393 ms (ragged), two 4096-token steps 419 ms
      (vanilla). The prior-context term fits to zero on these two points;
    * mixed: the chunk's prefill time plus the decode rows' cost above a B=1 decode step.
    Inputs: median ITL and c=1 TTFT. Everything else the sim reports (TTFT p90, TPOT p90, ITL
    p99, throughput at c >= 2) is a check against the measured run, not a fit.
    """
    decode_table: dict = field(default_factory=dict)   # padded batch -> ms
    prefill_fixed_ms: float = 27.6
    prefill_ms_per_token: float = 0.0445
    idle_ms: float = 1.0
    source: str = ""

    def decode_ms(self, padded_batch: int, ctx_read: int = 0) -> float:
        pts = sorted(self.decode_table.items())
        if padded_batch <= pts[0][0]:
            return pts[0][1]
        for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
            if padded_batch <= b1:
                return t0 + (t1 - t0) * (padded_batch - b0) / (b1 - b0)
        (b0, t0), (b1, t1) = pts[-2], pts[-1]
        return t1 + (t1 - t0) * (padded_batch - b1) / (b1 - b0)

    def prefill_ms(self, real_tokens: int, ctx_before: int = 0) -> float:
        return self.prefill_fixed_ms + self.prefill_ms_per_token * real_tokens

    def mixed_ms(self, real_tokens: int, ctx_before: int, padded_batch: int, ctx_read: int = 0) -> float:
        return self.prefill_ms(real_tokens) + self.decode_ms(padded_batch) - self.decode_ms(1)


# median ITL (ms) by concurrency, from the bench JSONs (measured.json)
VANILLA_DECODE = MeasuredCost({1: 9.91, 2: 11.65, 4: 13.56, 8: 19.76, 16: 20.03, 32: 29.97},
                              source="vanilla 0.32.0.1.3.0 median ITL, c=1..32")
RAGGED_DECODE = MeasuredCost({1: 9.31, 2: 10.33, 4: 12.74, 8: 17.36, 16: 18.76, 32: 28.92},
                             source="ragged e87a01a median ITL, c=1..32")

MODEL = "NousResearch/Hermes-3-Llama-3.1-8B"
BLOCKS_23 = 6782   # 23.55 x 9216-token requests, from the server log
BLOCKS_33 = 9495   # 32.97 x 9216-token requests (VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.42)

VANILLA_8 = EngineCfg(max_num_seqs=8, max_num_batched_tokens=4096, max_model_len=9216,
                      num_kv_blocks=BLOCKS_23, model=MODEL,
                      neuron_config={"num_batched_tokens_buckets": [1024, 2048, 4096],
                                     "num_seqs_buckets": [1, 2, 4, 8]})
RAGGED_8 = EngineCfg(max_num_seqs=8, max_num_batched_tokens=8192, max_model_len=9216,
                     long_prefill_token_threshold=8192, num_kv_blocks=BLOCKS_23, model=MODEL,
                     neuron_config={"num_batched_tokens_buckets": [1024, 2048, 4096, 8192],
                                    "num_seqs_buckets": [1, 2, 4, 8],
                                    "mixed_batching": True, "mixed_chunk_buckets": [4096]})
S64 = [1, 2, 4, 8, 16, 32, 64]
VANILLA_64 = EngineCfg(max_num_seqs=64, max_num_batched_tokens=8192, max_model_len=9216,
                       num_kv_blocks=BLOCKS_33, model=MODEL,
                       neuron_config={"num_batched_tokens_buckets": [1024, 2048, 4096, 8192],
                                      "num_seqs_buckets": S64})
RAGGED_64 = EngineCfg(max_num_seqs=64, max_num_batched_tokens=8192, max_model_len=9216,
                      long_prefill_token_threshold=8192, num_kv_blocks=BLOCKS_33, model=MODEL,
                      neuron_config={"num_batched_tokens_buckets": [1024, 2048, 4096, 8192],
                                     "num_seqs_buckets": S64,
                                     "mixed_batching": True, "mixed_chunk_buckets": [4096]})

# (label, config, cost, bench JSON prefix, concurrencies)
ARMS = [("vanilla", VANILLA_8, VANILLA_DECODE, "vanilla32L_vn0.32.0.1.3.0_tp4lnc2", [1, 4, 8]),
        ("ragged", RAGGED_8, RAGGED_DECODE, "ragged32Lc4096fs_ab44073_tp4lnc2", [1, 4, 8]),
        ("vanilla s64", VANILLA_64, VANILLA_DECODE, "s64vanilla", S64),
        ("ragged s64", RAGGED_64, RAGGED_DECODE, "s64ragged", S64)]


def workload(c: int) -> list[ReqSpec]:
    return [ReqSpec(f"c{c}r{k}", 0.0, 8192, 1024) for k in range(8 * c)]


def sim_summary(res: dict) -> dict:
    reqs = [r for r in res["requests"] if r["finished"] is not None]
    ttft = [r["first_token"] - r["arrival"] for r in reqs]
    tpot = [(r["finished"] - r["first_token"]) / (len(r["token_times"]) - 1) for r in reqs]
    itl = [b - a for r in reqs for a, b in zip(r["token_times"], r["token_times"][1:])]
    t0 = min(r["arrival"] for r in reqs)
    t1 = max(r["finished"] for r in reqs)
    return {"p90_ttft_ms": _pct(ttft, 90), "p90_tpot_ms": _pct(tpot, 90), "p99_itl_ms": _pct(itl, 99),
            "output_throughput": sum(len(r["token_times"]) for r in reqs) / ((t1 - t0) / 1e3)}


def measured(prefix: str, c: int) -> dict | None:
    """p90 metrics of the measured run (bench/vllm-mixed/measured.json, from the bench JSONs)."""
    f = Path(__file__).resolve().parents[2] / "bench" / "vllm-mixed" / "measured.json"
    return json.loads(f.read_text()).get(f"{prefix}_c{c}")


def main(out_dir: str, only: set):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, cfg, cost, prefix, concs in ARMS:
        if only and label not in only:
            continue
        for c in concs:
            res = run(cfg, workload(c), cost=cost, concurrency=c, detail_steps=0)
            (out / f"{label.replace(' ', '_')}_c{c}.json").write_text(json.dumps(res))
            row = {"arm": label, "c": c, "sim": sim_summary(res), "measured": measured(prefix, c)}
            rows.append(row)
            m = row["measured"] or {}
            s = row["sim"]
            print(f"{label:12s} c={c:<3d} " + "  ".join(
                f"{k.split('_')[1]}: sim {s[k]:8.1f} meas {m.get(k, float('nan')):8.1f}"
                for k in ("p90_ttft_ms", "p90_tpot_ms", "p99_itl_ms", "output_throughput")), flush=True)
    (out / "reality.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_reality", set(sys.argv[2:]))
