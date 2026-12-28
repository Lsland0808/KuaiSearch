#!/usr/bin/env bash
set -euo pipefail

# Unified aligned benchmark runner (Track 1 Recall + Track 2 Ranking)
# Usage:
#   bash p3/scripts/run_aligned_benchmark.sh --smoke
#   bash p3/scripts/run_aligned_benchmark.sh --eval-only
#   bash p3/scripts/run_aligned_benchmark.sh --all --resume

MODE=""
RESUME_FLAG=""
OUT_DIR="runs/aligned_eval"
P34_DIR="runs/phase3_4/full-v1"

for arg in "$@"; do
  case "$arg" in
    --smoke) MODE="smoke" ;;
    --eval-only) MODE="eval" ;;
    --all) MODE="all" ;;
    --resume) RESUME_FLAG="--resume" ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [[ -z "$MODE" ]]; then
  echo "Usage: $0 {--smoke|--eval-only|--all} [--resume]" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

echo "=== [1/4] Running unit tests ==="
pytest p3/ranking/test_aligned_eval.py -v

if [[ "$MODE" == "smoke" ]]; then
  echo "=== [2/4] Track 1 Recall (smoke=20) ==="
  python3 p3/eval/align_recall_leaderboard.py --out-dir "$OUT_DIR" --smoke 20 --reps 100 --skip-stress-b6b
  echo "=== [3/4] Track 2 Baseline Training (smoke) ==="
  python3 p3/ranking/align_baselines_train.py --p34-dir "$P34_DIR" --out-dir "$OUT_DIR" --smoke $RESUME_FLAG
  echo "=== [4/4] Track 2 Ranking Leaderboard (smoke) ==="
  python3 p3/ranking/align_ranking_leaderboard.py --p34-dir "$P34_DIR" --aligned-dir "$OUT_DIR" --smoke
  touch "$OUT_DIR/SMOKE_COMPLETE"
  exit 0
fi

if [[ "$MODE" == "eval" ]]; then
  echo "=== [2/4] Track 1 Recall (eval-only) ==="
  python3 p3/eval/align_recall_leaderboard.py --out-dir "$OUT_DIR" --eval-only
  echo "=== [3/4] Track 2 Ranking Leaderboard (frozen predictions only) ==="
  python3 p3/ranking/align_ranking_leaderboard.py --p34-dir "$P34_DIR" --aligned-dir "$OUT_DIR"
  touch "$OUT_DIR/EVAL_ONLY_COMPLETE"
  exit 0
fi

echo "=== [2/4] Track 1 Recall (full 4K + Stress-500 B6b) ==="
python3 p3/eval/align_recall_leaderboard.py --out-dir "$OUT_DIR" --reps 10000

echo "=== [3/4] Track 2 Baseline Training (3.46M x 5 seeds: DIN, DCN-V2, ESMM) ==="
python3 p3/ranking/align_baselines_train.py \
  --p34-dir "$P34_DIR" \
  --out-dir "$OUT_DIR" \
  --models B8_DIN_base,B9_DCNv2_base,B10_ESMM_base \
  $RESUME_FLAG

echo "=== [4/4] Track 2 Ranking Leaderboard (full 4-pool + 10k Bootstrap + Holm) ==="
python3 p3/ranking/align_ranking_leaderboard.py \
  --p34-dir "$P34_DIR" \
  --aligned-dir "$OUT_DIR" \
  --reps 10000

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$OUT_DIR/COMPLETE"
echo "=== DONE: $OUT_DIR/COMPLETE ==="
