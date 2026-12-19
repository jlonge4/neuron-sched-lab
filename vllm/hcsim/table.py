"""Side-by-side table of sim result files (one row per cell, one column group per file)."""
import json
import sys

files = sys.argv[1:]
data = {f: {(r["isl"], r["c"]): r for r in json.load(open(f))} for f in files}
cells = list(data[files[0]].keys())
metrics = [("tok_s", "{:.0f}"), ("ttft_p50", "{:.0f}"), ("ttft_p90", "{:.0f}"), ("itl_max", "{:.0f}"),
           ("itl_p99", "{:.0f}"), ("tpot_p90", "{:.1f}")]
for m, fmt in metrics:
    print(f"\n{m}")
    print(f"{'cell':12}" + "".join(f"{f.replace('res_', '').replace('calib2_', '').replace('.json', ''):>14}" for f in files))
    for c in cells:
        row = f"{c[0]}/c{c[1]:<6}"
        for f in files:
            r = data[f].get(c)
            row += f"{fmt.format(r[m]) if r else '-':>14}"
        print(row)
mr = "max_running"
print(f"\n{mr}")
for c in cells:
    print(f"{c[0]}/c{c[1]:<6}" + "".join(f"{data[f][c][mr]:>14}" for f in files))
