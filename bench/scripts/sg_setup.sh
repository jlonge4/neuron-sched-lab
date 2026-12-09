#!/bin/bash
# Phase A (no NeuronCores): clones, venv, wheels, Qwen3-8B download.
set -x
S=~/schedval/sg; mkdir -p $S; cd $S
[ -d sglang ] || { git clone -q https://github.com/sgl-project/sglang.git && git -C sglang checkout -q 43881a7; }
[ -d sglang-neuron ] || { git clone -q https://github.com/sgl-project/sglang-neuron.git && git -C sglang-neuron checkout -q 4e24326; }
git -C sglang log -1 --format=%h; git -C sglang-neuron log -1 --format=%h
[ -d venv ] || python3 -m venv venv
V=$S/venv/bin
N=https://pip.repos.neuron.amazonaws.com
$V/pip install -q --upgrade pip
$V/pip install -q torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
$V/pip install -q "torch-neuronx==2.14.3.0.282+dc70ffa" "neuronx-cc==2.28.7631.0+8f7b0cf5" "nki==0.7.0+37713544100.gfede04bb" --extra-index-url $N -c <(echo torch==2.14.0)
$V/python sglang-neuron/tools/sglang_runtime_requirements.py sglang/python > reqs.txt
$V/pip install -q -c <(echo torch==2.14.0) -r reqs.txt
$V/python -c "import torchvision" 2>/dev/null || $V/pip install -q --no-deps torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
$V/pip install -q --no-deps -e sglang-neuron
$V/pip install -q aiohttp
$V/pip list 2>/dev/null | grep -i -E "^(torch|neuron|nki|sglang|transformers|tokenizers)"
python3 -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-8B', allow_patterns=['*.json','*.safetensors','*.txt']))"
echo PHASE_A_DONE
