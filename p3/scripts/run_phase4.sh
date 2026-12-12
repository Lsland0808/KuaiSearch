#!/usr/bin/env bash
# ==============================================================================
# Project 3 Phase 4 Master Pipeline (Complexity Router + Case Studies + Final Report)
# Steps:
#   0: Preflight check (verify Phase 3 predictions & reports)
#   1: Complexity Router & Pareto Frontier sweep (Experiment 5, H4)
#   2: Automatic qualitative Case Study export
#   3: Aggregate Final Project Report (Phase 0-4) & Git commit/push
#   [Optional] --with-grpo: Gate check before optional lightweight GRPO
#
# Usage:
#   bash p3/scripts/run_phase4.sh
#   bash p3/scripts/run_phase4.sh --from-step 1 --force
# ==============================================================================
set -euo pipefail
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" || "$(hostname)" == zgc-v100-36-61 ]]; then
  echo "Legacy multi-GPU runner. Use p3/scripts/run_project3_v100.sh on a reserved GPU." >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
CFG="$ROOT/p3/configs/phase4.yaml"
LOG_DIR="$ROOT/logs"
STATE_DIR="$ROOT/.state"
mkdir -p "$LOG_DIR" "$STATE_DIR"

MASTER_LOG="$LOG_DIR/phase4_master.log"
FROM_STEP=0
FORCE=0
WITH_GRPO=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-step) FROM_STEP="$2"; shift 2 ;;
    --force)     FORCE=1; shift ;;
    --with-grpo) WITH_GRPO=1; shift ;;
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
  local done_file="$STATE_DIR/phase4_step${idx}.done"
  local step_log="$LOG_DIR/phase4_step${idx}_${name}.log"

  if (( idx < FROM_STEP )); then
    log "SKIP Step $idx ($name): < --from-step $FROM_STEP"
    return 0
  fi
  if (( FORCE == 0 )) && [[ -f "$done_file" ]]; then
    log "SKIP Step $idx ($name): already done ($done_file)"
    return 0
  fi

  log "START Step $idx ($name) -> log: $step_log"
  local t0=$SECONDS
  if "$@" >"$step_log" 2>&1; then
    local dt=$(( SECONDS - t0 ))
    touch "$done_file"
    log "DONE  Step $idx ($name) in ${dt}s"
  else
    local ec=$?
    log "FAIL  Step $idx ($name) exit=$ec — check $step_log"
    tail -n 30 "$step_log" | tee -a "$MASTER_LOG"
    exit "$ec"
  fi
}

log "============================================================"
log "Phase 4 Pipeline started (FROM_STEP=$FROM_STEP, FORCE=$FORCE, WITH_GRPO=$WITH_GRPO)"
log "============================================================"

step0_preflight() {
  set -euo pipefail
  test -f "$ROOT/p3/reports/phase3_bootstrap_slices.json"
  "$PY" -m py_compile p3/eval/complexity_router.py p3/eval/export_case_studies.py p3/scripts/07_summarize_final.py
  echo "[Step 0] Phase 4 preflight PASSED."
}
run_step 0 "preflight" step0_preflight

run_step 1 "complexity_router" "$PY" p3/eval/complexity_router.py --config "$CFG"
run_step 2 "export_case_studies" "$PY" p3/eval/export_case_studies.py --config "$CFG"

step3_final_report() {
  set -euo pipefail
  "$PY" p3/scripts/07_summarize_final.py --config "$CFG"
  if (( WITH_GRPO == 1 )); then
    echo "[GRPO Gate] Checking if Exp 3 PLE_CTR Tier4 > Tier3 is significant (p < 0.05)..."
    "$PY" -c "
import json
d = json.load(open('p3/reports/phase3_bootstrap_slices.json'))
sig = d.get('exp3_tier4_vs_tier3', {}).get('PLE_CTR', {}).get('GAUC', {}).get('significant_p05', False)
print('Exp 3 PLE_CTR significant_p05 =', sig)
if not sig:
    print('Gate NOT met: skipping optional GRPO per design risk mitigation policy.')
"
  fi
  git add p3/reports/phase4_router_pareto.json p3/reports/pareto_curve.csv \
          p3/reports/phase4_case_studies.md p3/reports/final_project_report.md 2>/dev/null || true
  if ! git diff --cached --quiet; then
    git commit -m "results(phase4): add Complexity Router Pareto frontier, Case Studies and Final Project Report"
    git push origin feat/phase4-router-delivery || echo "[Warn] git push failed; please push manually."
  fi
}
run_step 3 "final_report_and_push" step3_final_report

log "============================================================"
log "ALL PHASE 4 STEPS COMPLETED SUCCESSFULLY!"
log "============================================================"
