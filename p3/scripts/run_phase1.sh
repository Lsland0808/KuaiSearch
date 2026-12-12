#!/usr/bin/env bash
set -euo pipefail
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" || "$(hostname)" == zgc-v100-36-61 ]]; then
  echo "Legacy multi-GPU runner. Use p3/scripts/run_project3_v100.sh on a reserved GPU." >&2
  exit 1
fi

# Project 3 Phase 1 Unattended Pipeline (B1-B5 Retrieval + B8-B10 Ranking + Auto Git Commit/Push)
# Usage:
#   Use run_project3_v100.sh for the single-GPU pipeline.
#   bash p3/scripts/run_phase1.sh [--from-step N] [--force]

PROJ="$(cd "$(dirname "$0")/../.." && pwd)"
CFG="$PROJ/p3/configs/phase1.yaml"
PY="$PROJ/.venv/bin/python"
TORCHRUN="$PROJ/.venv/bin/torchrun"
LOG_DIR="$PROJ/logs"
STATE_DIR="$PROJ/.state"
MASTER_LOG="$LOG_DIR/phase1_master.log"

FROM_STEP=0
FORCE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-step) FROM_STEP="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p "$LOG_DIR" "$STATE_DIR" "$PROJ/models" "$PROJ/checkpoints"
cd "$PROJ"
export PATH="$HOME/.local/bin:$PROJ/.venv/bin:$PATH"
export PYTHONPATH="$PROJ/p3/retrieval:$PROJ/p3/ranking:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
# Use direct China mirrors for PyPI/ModelScope during unattended run
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true

log() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  echo "$msg" | tee -a "$MASTER_LOG"
}

CURRENT_STEP="init"
on_err() {
  local code=$?
  log "ERROR: Phase 1 failed at $CURRENT_STEP (exit code $code). Tail of step log:"
  if [[ -f "$LOG_DIR/phase1_${CURRENT_STEP}.log" ]]; then
    tail -n 30 "$LOG_DIR/phase1_${CURRENT_STEP}.log" | tee -a "$MASTER_LOG"
  fi
  exit $code
}
trap on_err ERR

run_step() {
  local num="$1"
  local name="$2"
  shift 2
  CURRENT_STEP="step${num}_${name}"
  local done_file="$STATE_DIR/phase1_step${num}.done"
  local step_log="$LOG_DIR/phase1_${CURRENT_STEP}.log"

  if (( num < FROM_STEP )); then
    log "SKIP Step $num ($name): < --from-step $FROM_STEP"
    return 0
  fi
  if [[ $FORCE -eq 0 && -f "$done_file" ]]; then
    log "SKIP Step $num ($name): already completed ($done_file exists)"
    return 0
  fi

  local t0=$(date +%s)
  log "START Step $num ($name) -> log: $step_log"
  "$@" > "$step_log" 2>&1
  local t1=$(date +%s)
  touch "$done_file"
  log "DONE  Step $num ($name) in $((t1 - t0))s"
}

log "============================================================"
log "Phase 1 Pipeline started (FROM_STEP=$FROM_STEP, FORCE=$FORCE)"
log "============================================================"

# Step 0: Install missing Python packages & download offline models via ModelScope
step0_deps_and_models() {
  echo "=== Installing Phase 1 Python deps via Tuna PyPI ==="
  uv pip install --python "$PY" --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    accelerate datasets peft einops sentencepiece

  echo "=== Downloading google/mt5-base via ModelScope ==="
  if [[ ! -f "$PROJ/models/mt5-base/config.json" ]]; then
    "$PY" -c '
from modelscope import snapshot_download
for cand in ["google/mt5-base", "AI-ModelScope/mt5-base"]:
    try:
        p = snapshot_download(cand, local_dir="./models/mt5-base")
        print("Downloaded mt5-base from", cand, "to", p)
        break
    except Exception as e:
        print("Candidate failed:", cand, e)
else:
    raise RuntimeError("Failed to download mt5-base from ModelScope")
'
  else
    echo "mt5-base already present."
  fi

  echo "=== Downloading Qwen/Qwen2.5-7B-Instruct via ModelScope ==="
  if [[ ! -f "$PROJ/models/Qwen2.5-7B-Instruct/config.json" ]]; then
    "$PY" -c '
from modelscope import snapshot_download
p = snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_dir="./models/Qwen2.5-7B-Instruct")
print("Downloaded Qwen2.5-7B-Instruct to", p)
'
  else
    echo "Qwen2.5-7B-Instruct already present."
  fi
}
run_step 0 "deps_and_models" step0_deps_and_models

# Step 1 (B1): Full BM25 eval + Top-100 cache
run_step 1 "b1_bm25" "$PY" "$PROJ/p3/retrieval/eval_bm25.py" --config "$CFG"

# Step 2 (B2): Fine-tune BGE-base on Dual RTX 5090 + Rebuild 6.63M Faiss + Eval
step2_bge_ft() {
  "$TORCHRUN" --nproc_per_node=2 --master_port=29501 \
    "$PROJ/p3/retrieval/train_bge.py" --config "$CFG"
  "$PY" "$PROJ/p3/retrieval/eval_bge_and_rebuild.py" --config "$CFG"
}
run_step 2 "b2_bge_ft" step2_bge_ft

# Step 3 (B4): BM25 + BGE-ft Hybrid Retrieval (Tier 1 baseline)
run_step 3 "b4_hybrid" "$PY" "$PROJ/p3/retrieval/eval_hybrid.py" --config "$CFG"

# Step 4 (B3): LC-Rec Generative Retrieval (3-level Residual K-Means + mT5-base + Trie Decoding)
step4_lcrec() {
  "$TORCHRUN" --nproc_per_node=2 --master_port=29502 \
    "$PROJ/p3/retrieval/run_lcrec.py" --config "$CFG"
}
run_step 4 "b3_lcrec" step4_lcrec

# Step 5 (B5): Single-turn LLM Query Rewrite + Same B4 Hybrid Retrieval on 4K Agent Subset
run_step 5 "b5_rewrite" "$PY" "$PROJ/p3/retrieval/eval_rewrite.py" --config "$CFG"

# Step 6: Prepare 17.8M compact rank feature matrices for B8-B10
run_step 6 "rank_features" "$PY" "$PROJ/p3/ranking/prepare_rank_features.py" --config "$CFG"

# Step 7 (B8-B10): Parallel Dual-GPU Ranking Baselines (GPU 0: FuxiCTR DIN+DCNv2 | GPU 1: torch-rechub ESMM+PLE)
step7_ranking_parallel() {
  CUDA_VISIBLE_DEVICES=0 "$PY" "$PROJ/p3/ranking/train_fuxictr.py" --config "$CFG" \
    > "$LOG_DIR/phase1_step7a_fuxictr.log" 2>&1 &
  local pid_a=$!

  CUDA_VISIBLE_DEVICES=1 "$PY" "$PROJ/p3/ranking/train_multitask.py" --config "$CFG" \
    > "$LOG_DIR/phase1_step7b_multitask.log" 2>&1 &
  local pid_b=$!

  local rc_a=0 rc_b=0
  wait "$pid_a" || rc_a=$?
  wait "$pid_b" || rc_b=$?
  echo "Step 7A (FuxiCTR DIN+DCNv2) exit=$rc_a | Step 7B (torch-rechub ESMM+PLE) exit=$rc_b"
  if [[ $rc_a -ne 0 || $rc_b -ne 0 ]]; then
    echo "--- Tail of step7a ---"; tail -n 25 "$LOG_DIR/phase1_step7a_fuxictr.log" || true
    echo "--- Tail of step7b ---"; tail -n 25 "$LOG_DIR/phase1_step7b_multitask.log" || true
    return 1
  fi
}
run_step 7 "b8_b10_ranking" step7_ranking_parallel

# Step 8: Summarize Phase 1 & auto git commit + push
step8_summarize_and_git() {
  "$PY" "$PROJ/p3/scripts/04_summarize_phase1.py" --config "$CFG"
  cat "$PROJ/p3/reports/phase1_summary.md"

  echo "=== Disk usage after Phase 1 ==="
  df -h /

  echo "=== Auto Git commit & push on feat/phase1-baselines ==="
  git add p3/reports/
  if ! git diff --cached --quiet; then
    git commit -m "feat(phase1): add B1-B5 retrieval and B8-B10 ranking baseline reports"
  fi
  # Push using proxy if needed or direct SSH
  git push origin feat/phase1-baselines || echo "WARN: git push failed (network); local commit is safely saved."
}
run_step 8 "summarize_and_git" step8_summarize_and_git

log "============================================================"
log "ALL PHASE 1 STEPS COMPLETED SUCCESSFULLY!"
log "Report: $PROJ/p3/reports/phase1_summary.md"
log "============================================================"
