"""Refit common/costmodel.py from hardware runs (hw_run.py output, e.g. bench/vllm/*__*.json).

    python fit_cost.py bench/vllm/*__*.json

Decode:  ms = a + b * padded_batch * max_model_len
Prefill: ms = c0 + c1 * real_tokens + c2 * real_tokens * prior_context
"""
import json
import sys

import numpy as np

P, D = [], []
for f in sys.argv[1:]:
    d = json.load(open(f))
    mml = d["config"]["max_model_len"]
    for s in d["steps"]:
        if s.get("measured_ms") is None:
            continue
        if s["kind"] == "prefill":
            P.append((s["actual_tokens"], s["ctx"], s["measured_ms"]))
        elif s["kind"] == "decode":
            D.append((s["decode_batch_padded"], mml, s["measured_ms"]))
P, D = np.array(P, float), np.array(D, float)
A = np.c_[np.ones(len(D)), D[:, 0] * D[:, 1]]
cd = np.linalg.lstsq(A, D[:, 2], rcond=None)[0]
ed = abs(A @ cd - D[:, 2]) / D[:, 2]
A = np.c_[np.ones(len(P)), P[:, 0], P[:, 0] * P[:, 1]]
cp = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
ep = abs(A @ cp - P[:, 2]) / P[:, 2]
print(f"decode_fixed_ms={cd[0]:.2f} decode_ms_per_row_token={cd[1]:.4g}  "
      f"({len(D)} steps, median error {100 * np.median(ed):.1f}%)")
print(f"prefill_fixed_ms={cp[0]:.1f} prefill_ms_per_token={cp[1]:.4g} prefill_ms_per_token_ctx={cp[2]:.3g}  "
      f"({len(P)} steps, median error {100 * np.median(ep):.1f}%)")
