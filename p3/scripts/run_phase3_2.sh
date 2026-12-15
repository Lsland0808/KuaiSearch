#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs/phase3_2 logs
exec 9>runs/phase3_2/queue.lock
flock -n 9 || exit 2
export PYTHONPATH="external/FuxiCTR:p3/retrieval:p3/ranking:p3/agent"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0
trap 'echo "FAILED line $LINENO $(date -Is)"' ERR
for stage in smoke full; do
  echo "$stage $(date -Is) $(git rev-parse HEAD)"
  opts=()
  if [[ "$stage" = smoke ]]; then opts+=(--smoke); fi
  .venv/bin/python -u p3/ranking/unified_rerank.py "${opts[@]}" "$@"
done
echo "COMPLETE $(date -Is)"
