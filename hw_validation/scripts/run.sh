#!/bin/bash
# usage: run.sh <scenario> <variant> <tag> [extra hw_run args]
cd ~/schedval
M=$(ls -d ~/.cache/huggingface/hub/models--NousResearch--Hermes-3-Llama-3.1-8B/snapshots/*)
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= NEURON_SKIP_EFA_AFFINITY=1 FI_EFA_ENABLE_SHM_TRANSFER=0
s=$1; v=$2; tag=$3; shift 3
python3 hw_run.py ~/schedval/neuron-sched-lab/vllm $s $v hw/${tag}.json --model $M "$@" > hw/${tag}.log 2>&1
echo "exit=$?" >> hw/${tag}.log
