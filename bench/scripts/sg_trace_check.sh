#!/bin/bash
# Convert every hardware run in ../sglang/runs to a TLA+ trace and replay it with TLC.
#   TLA2TOOLS=/path/to/tla2tools.jar ./sg_trace_check.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd); LAB=$HERE/../../sglang; RUNS=$HERE/../sglang/runs
JAR=${TLA2TOOLS:?set TLA2TOOLS to the path of tla2tools.jar}
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
for d in "$RUNS"/*/; do
  tag=$(basename "$d"); mod=Hw_$tag; w=$TMP/$tag; mkdir -p "$w"
  python3 "$HERE/sg_trace_convert.py" "$LAB" "$d" "$w" "$mod" > "$w/info.json" || { echo "ERROR $tag: convert"; continue; }
  cp "$LAB"/tla/*.tla "$w"/
  out=$(cd "$w" && java -Xmx4g -cp "$JAR" tlc2.TLC -workers auto -cleanup -metadir "$w/meta" -config "Trace_$mod.cfg" "Trace_$mod" 2>&1)
  if grep -q "No error has been found" <<<"$out"; then echo "ok    $tag"
  else line=$(grep -oE "^/\\\\ i = [0-9]+" <<<"$out" | tail -1 | grep -oE "[0-9]+")
       echo "FAIL  $tag: the spec refuses log line $((line + 1)) ($(sed -n "$((line + 1))p" "$w/Trace_$mod.events"))"; fi
done
