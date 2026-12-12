#!/usr/bin/env bash
# ==============================================================================
# Project 3 Phase 2 Master Pipeline (Unattended tmux runner with checkpointing)
# Steps:
#   0: Preflight check (verify Phase 1 BGE-ft, Faiss, Qwen2.5-7B, reports)
#   1: B6a Fixed Workflow & B6b Naive ReAct on 4K Agent Subset
#   2: Ours Full Multi-Turn Agentic Search (4 Tools + Three-State + 3-Level Relax)
#   3: Independent 500-Query Hard Multi-Constraint Stress Test
#   4: Offline Identical Intent Schema + Item Evidence Extraction (35K train + 4K test)
#   5: B7 (Tier 2) Pure LLM Listwise Ranking on 4K Agent Subset
#   6: Summarize Phase 2 Markdown/JSON Report & Git commit/push
#
# Usage:
#   bash p3/scripts/run_phase2.sh                   # Full run (resumes completed steps)
#   bash p3/scripts/run_phase2.sh --from-step 2     # Start from Step 2
#   bash p3/scripts/run_phase2.sh --force           # Ignore .done markers
#   bash p3/scripts/run_phase2.sh --smoke 20        # Fast 20-session end-to-end smoke test
# ==============================================================================
set -euo pipefail
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" || "$(hostname)" == zgc-v100-36-61 ]]; then
  echo "Legacy multi-GPU runner. Use p3/scripts/run_project3_v100.sh on a reserved GPU." >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
CFG="$ROOT/p3/configs/phase2.yaml"
LOG_DIR="$ROOT/logs"
STATE_DIR="$ROOT/.state"
mkdir -p "$LOG_DIR" "$STATE_DIR"

MASTER_LOG="$LOG_DIR/phase2_master.log"
FROM_STEP=0
FORCE=0
SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-step) FROM_STEP="$2"; shift 2 ;;
    --force)     FORCE=1; shift ;;
    --smoke)     SMOKE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"
}

run_step() {
  local idx="$1"
  local name="$2"
  shift 2
  local done_file="$STATE_DIR/phase2_step${idx}.done"
  local step_log="$LOG_DIR/phase2_step${idx}_${name}.log"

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
log "Phase 2 Pipeline started (FROM_STEP=$FROM_STEP, FORCE=$FORCE, SMOKE=$SMOKE)"
log "============================================================"

# Step 0: Preflight Check
step0_preflight() {
  set -euo pipefail
  test -d "$ROOT/models/Qwen2.5-7B-Instruct"
  test -d "$ROOT/models/bge-base-zh-kuaisearch-ft"
  test -f "$ROOT/data/indices/faiss_bge_ft_ivf4096_flat.index"
  test -d "$ROOT/data/indices/bm25s_items"
  test -f "$ROOT/data/processed/items_enriched.parquet"
  test -f "$ROOT/data/processed/agent_subset_train.parquet"
  test -f "$ROOT/data/processed/agent_subset_test_sessions.parquet"
  test -f "$ROOT/data/processed/agent_subset_test_rank.parquet"
  "$PY" -m py_compile p3/agent/*.py p3/scripts/05_summarize_phase2.py
  echo "[Step 0] Preflight check PASSED."
}
run_step 0 "preflight" step0_preflight

SMOKE_ARG=()
if (( SMOKE > 0 )); then
  SMOKE_ARG=(--smoke "$SMOKE")
fi

# Step 1: B6a Fixed Workflow & B6b Naive ReAct
run_step 1 "b6_baselines" "$PY" p3/agent/run_b6_baselines.py --config "$CFG" "${SMOKE_ARG[@]}"

# Step 2: Ours Full Multi-Turn Agentic Search
run_step 2 "ours_agentic_search" "$PY" p3/agent/run_agentic_search.py --config "$CFG" "${SMOKE_ARG[@]}"

# Step 3: Independent 500-Query Hard Multi-Constraint Stress Set
run_step 3 "stress_test_500" "$PY" p3/agent/build_stress_set.py --config "$CFG" "${SMOKE_ARG[@]}"

# Step 4: Offline Intent Schema + Item-Level Three-State Evidence Extraction (Train 35K + Test 4K)
run_step 4 "extract_intent_features" "$PY" p3/agent/extract_intent_features.py --config "$CFG" "${SMOKE_ARG[@]}"

# Step 5: B7 (Tier 2) Pure LLM Listwise Ranking
run_step 5 "b7_tier2_llm_rank" "$PY" p3/agent/eval_tier2_llm_rank.py --config "$CFG" "${SMOKE_ARG[@]}"

# Step 6: Summarize & Git Push (skip git push on smoke run)
step6_summarize() {
  set -euo pipefail
  if (( SMOKE > 0 )); then
    echo "[Step 6] Smoke test (${SMOKE} sessions) PASSED cleanly!"
    return 0
  fi
  "$PY" p3/scripts/05_summarize_phase2.py --config "$CFG"
  git add p3/reports/b6a_workflow.json p3/reports/b6b_naive_react.json \
          p3/reports/ours_agentic_search.json p3/reports/phase2_stress_test.json \
          p3/reports/b7_tier2_llm_rank.json p3/reports/phase2_summary.md \
          p3/reports/phase2_summary.json 2>/dev/null || true
  if ! git diff --cached --quiet; then
    git commit -m "results(phase2): add B6a/B6b/Ours/Stress-500/B7-Tier2 reports and summary"
    git push origin feat/phase2-agentic-search || echo "[Warn] git push failed; please push manually."
  fi
}
run_step 6 "summarize_and_push" step6_summarize

log "============================================================"
log "ALL PHASE 2 STEPS COMPLETED SUCCESSFULLY!"
log "============================================================"
