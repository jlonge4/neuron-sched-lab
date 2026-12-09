#!/bin/bash
# Phase B: one SGLang server per variant (loopback only), replay the lab workload, stop the server.
S=~/schedval/sg; V=$S/venv/bin; cd ~/schedval; mkdir -p sghw
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*)
# own compile caches: vllm-neuron leaves lock files in the default /tmp/hlo_cache, which the plugin refuses
export TORCH_NEURONX_NEFF_CACHE_DIR=/tmp/sg_neff_cache TORCH_NEURONX_HLO_CACHE_DIR=/tmp/sg_hlo_cache
export SGLANG_PLATFORM=neuron PYTHONPATH=$S/sglang/python HF_HUB_OFFLINE=1 NEURON_SKIP_EFA_AFFINITY=1 FI_EFA_ENABLE_SHM_TRANSFER=0
BASE="--model-path $M --tp-size 4 --chunked-prefill-size 2048 --max-running-requests 64 --max-total-tokens 131072 --mem-fraction-static 0.6 --host 127.0.0.1 --port 30000"
run() {  # tag scenario variant extra-flags...
  tag=$1 sc=$2 v=$3; shift 3
  [ -f sghw/$tag.json ] && return
  echo "$(date +%T) start $tag $*" >> sghw/queue.log
  $V/python -m sglang.launch_server $BASE "$@" > sghw/$tag.server.log 2>&1 &
  pid=$!; t0=$(date +%s)
  until curl -sf http://127.0.0.1:30000/health >/dev/null; do
    kill -0 $pid 2>/dev/null || { echo "$(date +%T) SERVER_DIED $tag" >> sghw/queue.log; return; }
    [ $(( $(date +%s) - t0 )) -gt 5400 ] && { echo "$(date +%T) SERVER_TIMEOUT $tag" >> sghw/queue.log; kill $pid; return; }
    sleep 10
  done
  echo "$(date +%T) ready $tag after $(( $(date +%s) - t0 ))s" >> sghw/queue.log
  $V/python ~/schedval/sg_client.py $S/../neuron-sched-lab/sglang $sc $v sghw/$tag.json --vocab 150000 > sghw/$tag.client.log 2>&1
  echo "$(date +%T) done $tag $(tail -1 sghw/$tag.client.log | cut -c1-400)" >> sghw/queue.log
  kill $pid; wait $pid 2>/dev/null; sleep 5
}
run burst__0 burst 0 --context-length 8192
run burst__1 burst 1 --context-length 8192 --prefill-decode-interval 1
run decode_context__1 decode_context 1 --context-length 32768
run long_prompt_chunking__0 long_prompt_chunking 0 --context-length 32768
run long_prompt_chunking__2 long_prompt_chunking 2 --context-length 32768 --prefill-decode-interval 1
run decode_context__0 decode_context 0 --context-length 8192
echo ALLDONE >> sghw/queue.log
