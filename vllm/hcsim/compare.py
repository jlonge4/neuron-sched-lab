"""Compare sim rows against the measured hc bench JSONs."""
import glob
import json
import re
import sys

import os
MEAS_DIR = os.environ.get("HC_BENCH_DIR", "bench/final")  # jlonge4/vllm-neuron combined-v1 bench/final
ARM_FILE = {"stock": "stockAhc_31403d8", "fix1": "mixedhc_fb0ae33"}


def measured(arm, isl, osl, c):
    f = f"{MEAS_DIR}/{ARM_FILE[arm]}_tp4lnc2_isl{isl}_osl{osl}_c{c}.json"
    d = json.load(open(f))
    return {"tok_s": d["output_throughput"], "ttft_p50": d["p50_ttft_ms"],
            "ttft_p90": d["p90_ttft_ms"], "tpot_p90": d["p90_tpot_ms"],
            "itl_p99": d["notes"]["itl_p99_ms_from_itls"], "itl_max": d["notes"]["itl_max_ms_from_itls"],
            "duration_s": d["duration"]}


def main(paths):
    keys = ["tok_s", "ttft_p50", "ttft_p90", "tpot_p90", "itl_max"]
    for p in paths:
        rows = json.load(open(p))
        print(f"== {p}")
        print(f"{'cell':16}" + "".join(f"{k:>22}" for k in keys))
        errs = {k: [] for k in keys}
        for r in rows:
            m = measured(r["arm"], r["isl"], r["osl"], r["c"])
            line = f"{r['isl']}/{r['osl']} c{r['c']:<4}"
            for k in keys:
                e = (r[k] - m[k]) / m[k] * 100
                errs[k].append(abs(e))
                line += f"{r[k]:>9.0f} vs {m[k]:>6.0f} {e:+4.0f}%"
            print(line)
        print("median |err| %: " + "  ".join(f"{k} {sorted(v)[len(v)//2]:.0f}" for k, v in errs.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
