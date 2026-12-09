#!/bin/bash
# One server per lab trace_suite trace, sgtrace plugin logging scheduler state. Binds 127.0.0.1 only.
S=~/schedval/sg; V=$S/venv; OUT=~/schedval/sgtrace_out; LAB=~/schedval/neuron-sched-lab/sglang
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/ | head -1)
export TORCH_NEURONX_NEFF_CACHE_DIR=/tmp/sg_neff_cache TORCH_NEURONX_HLO_CACHE_DIR=/tmp/sg_hlo_cache
export SGLANG_PLATFORM=neuron PYTHONPATH=$S/sglang/python HF_HUB_OFFLINE=1 NEURON_SKIP_EFA_AFFINITY=1 FI_EFA_ENABLE_SHM_TRANSFER=0
BASE="--model-path $M --tp-size 4 --chunked-prefill-size 512 --max-running-requests 4 --context-length 4096 --mem-fraction-static 0.6 --host 127.0.0.1 --port 30000"
mkdir -p $OUT; Q=$OUT/queue.log
run() { # tag name variant flags
  tag=$1; name=$2; v=$3; shift 3
  d=$OUT/$tag; rm -rf $d; mkdir -p $d
  echo "$(date +%T) start $tag: $*" >> $Q
  SG_TRACE_OUT=$d $V/bin/python -m sglang.launch_server $BASE "$@" > $d/server.log 2>&1 &
  sp=$!; t=0
  until curl -sf http://127.0.0.1:30000/health >/dev/null; do
    sleep 10; t=$((t+10))
    if ! kill -0 $sp 2>/dev/null || [ $t -gt 5400 ]; then echo "$(date +%T) FAIL $tag server (t=$t)" >> $Q; tail -5 $d/server.log >> $Q; return; fi
  done
  sleep 30; echo "$(date +%T) up $tag after ${t}s" >> $Q
  $V/bin/python ~/schedval/sg_trace_client.py $LAB $name $v $d/workload.json > $d/client.log 2>&1
  sleep 5; tail -1 $d/client.log >> $Q
  kill $sp; sleep 20; for p in $(ps -eo pid,args | grep "[s]glang.launch_server" | awk '{print $1}'); do kill -9 $p; done; sleep 10
  echo "$(date +%T) done $tag events=$(wc -l < $(ls $d/*.jsonl | head -1) 2>/dev/null)" >> $Q
}
NO="--disable-overlap-schedule"
# overlap loop (SGLang's default), logged with launch events by the updated sgtrace plugin
run burst_0_overlap burst 0 --max-total-tokens 65536
run long_prompt_0_overlap long_prompt 0 --max-total-tokens 65536
run long_prompt_1_overlap long_prompt 1 --max-total-tokens 65536 --prefill-decode-interval 1
run idle_clear_0_overlap idle_clear 0 --max-total-tokens 65536 --prefill-decode-interval 1 --prefill-decode-interval-min-bs 1
run burst_0 burst 0 --max-total-tokens 65536 $NO
run arrivals_0 arrivals 0 --max-total-tokens 65536 $NO
run long_prompt_0 long_prompt 0 --max-total-tokens 65536 $NO
run long_prompt_1 long_prompt 1 --max-total-tokens 65536 --prefill-decode-interval 1 $NO
run interval_0 interval 0 --max-total-tokens 65536 --prefill-decode-interval 2 $NO
run interval_1 interval 1 --max-total-tokens 65536 --prefill-decode-interval 1 --prefill-decode-interval-min-bs 3 $NO
run idle_clear_0 idle_clear 0 --max-total-tokens 65536 --prefill-decode-interval 1 --prefill-decode-interval-min-bs 1 $NO
run lpm_0 lpm 0 --max-total-tokens 65536 --schedule-policy lpm $NO
run retraction_0 retraction 0 --max-total-tokens 2560 --schedule-conservativeness 0.1 $NO
echo "$(date +%T) ALLDONE" >> $Q
