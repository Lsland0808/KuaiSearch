#!/usr/bin/env bash
# ==============================================================================
# Project 3 Phase 3 Master Pipeline (Unattended tmux runner with checkpointing)
# Steps:
#   0: Preflight check (verify Phase 2 agent_item_evidence_*.parquet)
#   1: Prepare row-aligned Tier 3 + Tier 4 (+13 Agent features) NumPy matrices
#   2: Dual-GPU parallel training: GPU 0 (DIN & DCN-V2) || GPU 1 (PLE + 3 Ablations)
#   3: Session-level 1000x Paired Bootstrap (Exp 2 & Exp 3) + 4-Slice Diagnostics (Exp 4)
#   4: Summarize Phase 3 Markdown/JSON Report & Git commit/push
#
# Usage:
#   bash p3/scripts/run_phase3.sh
#   bash p3/scripts/run_phase3.sh --from-step 2
#   bash p3/scripts/run_phase3.sh --smoke
# ==============================================================================
set -euo pipefail
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" || "$(hostname)" == zgc-v100-36-61 ]]; then
  echo "Legacy multi-GPU runner. Use p3/scripts/run_project3_v100.sh on a reserved GPU." >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
CFG="$ROOT/p3/configs/phase3.yaml"
LOG_DIR="$ROOT/logs"
STATE_DIR="$ROOT/.state"
mkdir -p "$LOG_DIR" "$STATE_DIR"

MASTER_LOG="$LOG_DIR/phase3_master.log"
FROM_STEP=0
FORCE=0
SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-step) FROM_STEP="$2"; shift 2 ;;
    --force)     FORCE=1; shift ;;
    --smoke)     SMOKE=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

export PYTHONUNBUFFERED=1

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"
}

run_step() {
  local idx="$1"
  local name="$2"
  shift 2
  local done_file="$STATE_DIR/phase3_step${idx}.done"
  local step_log="$LOG_DIR/phase3_step${idx}_${name}.log"

  if (( SMOKE == 0 )); then
    if (( idx < FROM_STEP )); then
      log "SKIP Step $idx ($name): < --from-step $FROM_STEP"
      return 0
    fi
    if (( FORCE == 0 )) && [[ -f "$done_file" ]]; then
      log "SKIP Step $idx ($name): already done ($done_file)"
      return 0
    fi
  fi

  log "START Step $idx ($name) -> log: $step_log"
  local t0=$SECONDS
  if "$@" >"$step_log" 2>&1; then
    local dt=$(( SECONDS - t0 ))
    if (( SMOKE == 0 )); then
      touch "$done_file"
    fi
    log "DONE  Step $idx ($name) in ${dt}s"
  else
    local ec=$?
    log "FAIL  Step $idx ($name) exit=$ec — check $step_log"
    tail -n 30 "$step_log" | tee -a "$MASTER_LOG"
    exit "$ec"
  fi
}

log "============================================================"
log "Phase 3 Pipeline started (FROM_STEP=$FROM_STEP, FORCE=$FORCE, SMOKE=$SMOKE)"
log "============================================================"

step0_preflight() {
  set -euo pipefail
  test -f "$ROOT/data/processed/agent_subset_train.parquet"
  test -f "$ROOT/data/processed/agent_subset_test_rank.parquet"
  if (( SMOKE == 0 )); then
    test -f "$ROOT/data/processed/agent_outputs/agent_item_evidence_train.parquet"
    test -f "$ROOT/data/processed/agent_outputs/agent_item_evidence_test.parquet"
  fi
  "$PY" -m py_compile p3/ranking/prepare_collab_features.py p3/ranking/train_collab_ranking.py \
                      p3/eval/bootstrap_and_slices.py p3/scripts/06_summarize_phase3.py
  echo "[Step 0] Phase 3 preflight PASSED."
}
run_step 0 "preflight" step0_preflight

if (( SMOKE == 1 )); then
  run_step 1 "prepare_collab_features" "$PY" p3/ranking/prepare_collab_features.py --config "$CFG" --smoke 2000
else
  run_step 1 "prepare_collab_features" "$PY" p3/ranking/prepare_collab_features.py --config "$CFG"
fi

step2_train_parallel() {
  set -euo pipefail
  local extra=()
  if (( SMOKE == 1 )); then extra=(--smoke); fi
  CUDA_VISIBLE_DEVICES=0 "$PY" p3/ranking/train_collab_ranking.py --config "$CFG" --family fuxictr "${extra[@]}" \
    >"$LOG_DIR/phase3_step2_gpu0_fuxictr.log" 2>&1 &
  local pid0=$!
  CUDA_VISIBLE_DEVICES=1 "$PY" p3/ranking/train_collab_ranking.py --config "$CFG" --family ple "${extra[@]}" \
    >"$LOG_DIR/phase3_step2_gpu1_ple.log" 2>&1 &
  local pid1=$!
  wait "$pid0"
  wait "$pid1"
  echo "[Step 2] Dual-GPU collaborative ranking (DIN/DCN-V2 + PLE & 3 Ablations) finished."
}
run_step 2 "train_collab_ranking" step2_train_parallel

if (( SMOKE == 1 )); then
  run_step 3 "bootstrap_and_slices" "$PY" p3/eval/bootstrap_and_slices.py --config "$CFG" --smoke
else
  run_step 3 "bootstrap_and_slices" "$PY" p3/eval/bootstrap_and_slices.py --config "$CFG"
fi

step4_summarize() {
  set -euo pipefail
  "$PY" p3/scripts/06_summarize_phase3.py --config "$CFG"
  if (( SMOKE == 1 )); then
    echo "[Step 4] Phase 3 smoke test PASSED!"
    return 0
  fi
  git add p3/reports/phase3_fuxictr_collab.json p3/reports/phase3_ple_collab.json \
          p3/reports/phase3_bootstrap_slices.json p3/reports/phase3_summary.md \
          p3/reports/phase3_summary.json 2>/dev/null || true
  if ! git diff --cached --quiet; then
    git commit -m "results(phase3): add Tier3 vs Tier4 collab ranking, ablations, 1000x Bootstrap and slice reports"
    git push origin feat/phase3-collab-ranking || echo "[Warn] git push failed; please push manually."
  fi
}
run_step 4 "summarize_and_push" step4_summarize

log "============================================================"
log "ALL PHASE 3 STEPS COMPLETED SUCCESSFULLY!"
log "============================================================"
