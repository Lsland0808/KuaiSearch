#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs/phase3_3 logs
exec 9>runs/phase3_3/queue.lock
flock -n 9 || exit 2
export PYTHONPATH="external/FuxiCTR:p3/retrieval:p3/ranking:p3/agent"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
trap 'echo "FAILED line $LINENO $(date -Is)"' ERR
mode=${1:---all}
case "$mode" in --all|--smoke) ;; *) exit 2;; esac
if (( $# )); then shift; fi
echo "start $(git rev-parse HEAD) $(date -Is)"
.venv/bin/python p3/ranking/test_robust.py
.venv/bin/python -u p3/ranking/robust_queue.py --smoke "$@"
echo "SMOKE PASSED $(date -Is)"
if [[ "$mode" == --all ]]; then
  .venv/bin/python -u p3/ranking/robust_queue.py "$@"
fi
echo "COMPLETE $(date -Is)"
