#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs/phase3_4 logs
exec 9>runs/phase3_4/queue.lock
flock -n 9 || exit 2
export PYTHONPATH="external/FuxiCTR:p3/retrieval:p3/ranking:p3/agent"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
trap 'echo "FAILED line $LINENO $(date -Is)"' ERR
echo "start $(git rev-parse HEAD) $(date -Is)"
.venv/bin/python p3/ranking/test_robust.py
.venv/bin/python p3/ranking/test_scale.py
.venv/bin/python -u p3/ranking/scale_queue.py "$@"
echo "COMPLETE $(date -Is)"
