"""Re-run every scenario and write compact per-variant JSON for the explorer page."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from .harness import run
from .metrics import summarize
from .scenarios import scenarios

KIND = {"prefill": 0, "decode": 1, "idle": 2}


def compact(res: dict) -> dict:
    steps = res["steps"]
    rnd = lambda x: round(x, 2)  # noqa: E731
    cols = {
        "t": [rnd(s["t_start"]) for s in steps],
        "d": [rnd(s["t_end"] - s["t_start"]) for s in steps],
        "k": [KIND[s["kind"]] for s in steps],
        "a": [s["actual_tokens"] for s in steps],
        "p": [s["padded_tokens"] for s in steps],
        "w": [s["waiting"] for s in steps],
        "r": [s["running"] for s in steps],
        "s": [s["stalled_decodes"] for s in steps],
        "kv": [s["kv_used_blocks"] for s in steps],
    }
    detail = []
    for s in steps:
        if s.get("detail") is None:
            break
        d = s["detail"]
        detail.append({"i": s["step"], "t": rnd(s["t_start"]), "d": rnd(s["t_end"] - s["t_start"]),
                       "k": s["kind"], "st": s["state"], **d})
    reqs = []
    for r in res["requests"]:
        tt = r["token_times"]
        gaps = [b - a for a, b in zip(tt, tt[1:])]
        med = statistics.median(gaps) if gaps else 0
        stalls = [[rnd(a), rnd(b)] for a, b in zip(tt, tt[1:]) if med and b - a > 2.5 * med][:60]
        reqs.append({"id": r["rid"], "arr": rnd(r["arrival"]),
                     "adm": None if r["admitted"] is None else rnd(r["admitted"]),
                     "ft": None if r["first_token"] is None else rnd(r["first_token"]),
                     "fin": None if r["finished"] is None else rnd(r["finished"]),
                     "pl": r["prompt"], "ol": r["output"], "hit": r["prefix_hit"],
                     "stalls": stalls})
    return {"steps": cols, "detail": detail, "reqs": reqs,
            "kv_total": res["config"]["num_kv_blocks"], "config": res["config"],
            "buckets": res["buckets"], "max_kv_concurrent": res["max_kv_concurrent"]}


def main(out_dir: str):
    out = Path(out_dir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    index = []
    for name, desc, wl, variants in scenarios():
        entry = {"name": name, "description": desc, "n_requests": len(wl), "variants": []}
        for k, (label, cfg) in enumerate(variants):
            res = run(cfg, wl)
            vid = f"{name}__{k}"
            (out / "data" / f"{vid}.json").write_text(json.dumps(compact(res), separators=(",", ":")))
            cfg_d = res["config"]
            entry["variants"].append({
                "id": vid, "label": label, "summary": summarize(res),
                "config": {k2: cfg_d[k2] for k2 in ("max_num_seqs", "max_num_batched_tokens",
                                                   "max_model_len", "num_kv_blocks", "block_size",
                                                   "enable_prefix_caching", "neuron_config",
                                                   "scheduler_cls")},
            })
            print(vid, label, flush=True)
        index.append(entry)
    (out / "data" / "index.json").write_text(json.dumps(index, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "site")
