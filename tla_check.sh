#!/usr/bin/env bash
# Check the TLA+ models of both labs with TLC.
#
#   TLA2TOOLS=/path/to/tla2tools.jar ./tla_check.sh            # model checking + trace validation
#   TLA2TOOLS=... ./tla_check.sh mc                             # model checking only
#   TLA2TOOLS=... ./tla_check.sh traces [vllm|sglang] [NAME]    # trace validation only
#
# Model checking runs each MC_*.cfg and compares the result with the outcome its first line
# expects. Trace validation replays every logged run of the real scheduler (tla/traces.tar.xz,
# unpacked fresh on each run; regenerate with `python -m simlab.trace_export tla/traces`) and expects
# no error. A trace failure prints the log line the spec refused; look it up in the trace's
# .events file to see which event it was.
set -u
JAR=${TLA2TOOLS:?set TLA2TOOLS to the path of tla2tools.jar}
JAVA=${JAVA:-java}
HERE=$(cd "$(dirname "$0")" && pwd)
MODE=${1:-all}
ONLY_LAB=${2:-}
ONLY_NAME=${3:-}
if [[ ! -f $JAR ]]; then
  echo "TLA2TOOLS=$JAR is not a file. Point it at your tla2tools.jar, e.g. TLA2TOOLS=\$HOME/tla/tla2tools.jar" >&2
  exit 2
fi
if [[ ! -d $HERE/vllm/tla || ! -d $HERE/sglang/tla ]]; then
  echo "Run this script from a clone of the repo: git clone https://github.com/jlonge4/neuron-sched-lab" >&2
  exit 2
fi
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail=0

tlc() {  # dir module cfg
  (cd "$1" && "$JAVA" -Xmx6g -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers auto -cleanup -noGenerateSpecTE \
     -metadir "$TMP/meta-$2-$RANDOM" -config "$3" "$2" 2>&1)
}

if [[ $MODE == all || $MODE == mc ]]; then
  for lab in vllm sglang; do
    [[ -n $ONLY_LAB && $ONLY_LAB != "$lab" ]] && continue
    dir="$HERE/$lab/tla"
    for cfg in "$dir"/MC_*.cfg; do
      mod=$(basename "$cfg" .cfg)   # a cfg named after its MC module, else the lab's first MC module
      [[ -f $dir/$mod.tla ]] || mod=$(ls "$dir"/MC_*.tla | head -1 | xargs basename | sed 's/\.tla$//')
      expect=$(head -1 "$cfg" | grep -o 'to \(FAIL\|PASS\)' | awk '{print $2}')
      printf '...   %s %s\r' "$lab" "$(basename "$cfg")"
      out=$(tlc "$dir" "$mod" "$(basename "$cfg")")
      if grep -q "No error has been found" <<<"$out"; then got=PASS
      elif grep -q "Invariant BoundedDecodeStall is violated" <<<"$out"; then got=FAIL
      else got=ERROR; fi
      if [[ $got == "$expect" ]]; then echo "ok    $lab $(basename "$cfg"): $got as expected"
      else echo "FAIL  $lab $(basename "$cfg"): expected $expect, got $got"; fail=1
           grep -E "Error|violated|Temporal|Deadlock|line [0-9]+" <<<"$out" | head -8 | sed 's/^/        /'; fi
    done
  done
fi

if [[ $MODE == all || $MODE == traces ]]; then
  for lab in vllm sglang; do
    [[ -n $ONLY_LAB && $ONLY_LAB != "$lab" ]] && continue
    dir="$HERE/$lab/tla"
    rm -rf "$dir/traces" && tar xJf "$dir/traces.tar.xz" -C "$dir"   # always the committed set
    work="$TMP/$lab"; mkdir -p "$work"
    cp "$dir"/*.tla "$work"/
    for t in "$dir"/traces/Trace_*.tla; do
      name=$(basename "$t" .tla)
      [[ -n $ONLY_NAME && $name != *"$ONLY_NAME"* ]] && continue
      cp "$t" "$dir/traces/$name.cfg" "$work"/
      printf '...   %s %s\r' "$lab" "$name"
      start=$SECONDS
      out=$(tlc "$work" "$name" "$name.cfg")
      took="($((SECONDS - start))s)"
      if grep -q "No error has been found" <<<"$out"; then
        echo "ok    $lab $name $took"
      else
        fail=1
        line=$(grep -oE "^/\\\\ i = [0-9]+" <<<"$out" | tail -1 | grep -oE "[0-9]+")
        if grep -q "Deadlock reached" <<<"$out" && [[ -n $line ]]; then
          ev=$(sed -n "$((line + 1))p" "$dir/traces/$name.events")
          echo "FAIL  $lab $name: the spec refuses log line $((line + 1)) ($ev)"
        else
          echo "FAIL  $lab $name:"; grep -E "Error|violated|line [0-9]+" <<<"$out" | head -8 | sed 's/^/        /'
        fi
      fi
    done
  done
fi
exit $fail
