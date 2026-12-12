#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs .state/v100 checkpoints p3/reports
exec 9>.state/v100/lock
flock -n 9 || { echo "Existing V100 pipeline holds the lock"; exit 1; }
exec >>logs/master.log 2>&1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/p3/retrieval:$PWD/p3/ranking:$PWD/p3/agent"
export CUDA_VISIBLE_DEVICES=GPU-cac038e1-7f07-7f58-675c-c86f4add96a3
unset RANK LOCAL_RANK WORLD_SIZE
exec .venv/bin/python p3/scripts/v100_pipeline.py "$@"
