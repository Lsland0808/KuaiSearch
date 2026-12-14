#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
mkdir -p logs .state runs/phase5
exec 9>.state/phase5.lock
flock -n 9 || { echo "phase5 already running"; exit 1; }
export CUDA_VISIBLE_DEVICES=GPU-cac038e1-7f07-7f58-675c-c86f4add96a3
[[ $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) -gt 30000 ]] || { echo "GPU busy"; exit 1; }
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/p3/retrieval:$PWD/p3/ranking:$PWD/p3/agent:$PWD/p3/eval"
unset RANK LOCAL_RANK WORLD_SIZE
if (( $# == 0 )); then set -- --tag v2; fi
exec .venv/bin/python p3/rsi/run.py "$@"
