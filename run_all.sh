#!/usr/bin/env bash
# Runs every experiment: stages 1-4 of our server, then vLLM, same load test each.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/.venvs/vllm/bin/python}
VLLM=${VLLM:-$HOME/.venvs/vllm/bin/vllm}
export HF_HUB_OFFLINE=1
mkdir -p results logs

wait_up() { for _ in $(seq 300); do curl -sf "$1" >/dev/null && return; sleep 1; done; echo "server failed"; exit 1; }

run() {  # tag, health url, server cmd...
  local tag=$1 url=$2; shift 2
  "$@" >"logs/$tag.log" 2>&1 & local pid=$!
  trap "kill $pid 2>/dev/null" EXIT
  wait_up "$url"
  "$PY" loadtest.py --tag "$tag" --scenario burst
  "$PY" loadtest.py --tag "$tag" --scenario mixed
  kill $pid; wait $pid 2>/dev/null || true; trap - EXIT
  sleep 3  # let the GPU memory free up
}

for s in ${STAGES:-1 2 3 4}; do
  run "stage$s" http://127.0.0.1:8000/health "$PY" server.py --stage "$s"
done
# system nvcc is too old for the FlashInfer sampler JIT; use the PyTorch sampler
export VLLM_USE_FLASHINFER_SAMPLER=0
run vllm http://127.0.0.1:8000/health "$VLLM" serve Qwen/Qwen3-1.7B --served-model-name Qwen/Qwen3-1.7B \
  --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.92 --max-num-seqs 32 --port 8000
"$PY" plot.py
