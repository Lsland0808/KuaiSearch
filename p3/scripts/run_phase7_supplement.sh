#!/usr/bin/env bash
set -euo pipefail

SMOKE=0
RESUME="--resume"
OUT_DIR="runs/phase7_supplement"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; OUT_DIR="runs/phase7_supplement_smoke"; shift ;;
    --no-resume) RESUME=""; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

PYTHON="${PYTHON:-/root/anaconda3/envs/PytorchMamba/bin/python}"
export PYTHONPATH="/mnt/share/lixuanlin/project3/p6_overlay:/mnt/share/lixuanlin/project3/.venv/lib/python3.10/site-packages"
export CUDA_VISIBLE_DEVICES=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export TOKENIZERS_PARALLELISM=false

mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/reports"
LOG="${OUT_DIR}/logs/master.log"

SMOKE_FLAG=""
STRESS_SMOKE=0
if [[ "${SMOKE}" -eq 1 ]]; then
  SMOKE_FLAG="--smoke"
  STRESS_SMOKE=20
fi

echo "=== [Phase 7] START $(date -Iseconds) SMOKE=${SMOKE} OUT_DIR=${OUT_DIR} GPU=${CUDA_VISIBLE_DEVICES} ===" | tee -a "${LOG}"

# Stage 1 (P0-1): Stress-500 distilled student eval (separate generate & retrieve processes for clean VRAM/timm isolation)
echo "--- [Stage 1/5] Stress-500 distilled students (generate) $(date -Iseconds) ---" | tee -a "${LOG}"
"${PYTHON}" -u p3/distill/eval_stress500_students.py \
  --phase generate --out-dir "${OUT_DIR}" \
  --smoke "${STRESS_SMOKE}" 2>&1 | tee -a "${LOG}"
echo "--- [Stage 1/5] Stress-500 distilled students (retrieve) $(date -Iseconds) ---" | tee -a "${LOG}"
"${PYTHON}" -u -c 'import sys, runpy; sys.modules["timm"]=None; sys.argv=["p3/distill/eval_stress500_students.py"]+sys.argv[1:]; runpy.run_path("p3/distill/eval_stress500_students.py", run_name="__main__")' \
  --phase retrieve --out-dir "${OUT_DIR}" \
  --smoke "${STRESS_SMOKE}" 2>&1 | tee -a "${LOG}"

# Stage 2 (P0-2): 3-way Router end-to-end ranking eval (D6 / qwen15b_compact+Cache -> D7)
echo "--- [Stage 2/5] Router E2E ranking (5-seed D6/D7) $(date -Iseconds) ---" | tee -a "${LOG}"
"${PYTHON}" -u -c 'import sys, runpy; sys.modules["timm"]=None; sys.argv=["p3/distill/eval_router_e2e_ranking.py"]+sys.argv[1:]; runpy.run_path("p3/distill/eval_router_e2e_ranking.py", run_name="__main__")' \
  --out-dir "${OUT_DIR}" ${SMOKE_FLAG} 2>&1 | tee -a "${LOG}"

# Stage 3 (P1): D7 (BCE) 6-group feature ablation (3.46M x 5 seeds)
echo "--- [Stage 3/5] D7 (BCE) 6-group feature ablation $(date -Iseconds) ---" | tee -a "${LOG}"
"${PYTHON}" -u -c 'import sys, runpy; sys.modules["timm"]=None; sys.argv=["p3/ranking/run_bce_ablation.py"]+sys.argv[1:]; runpy.run_path("p3/ranking/run_bce_ablation.py", run_name="__main__")' \
  --out-dir "${OUT_DIR}" ${SMOKE_FLAG} ${RESUME} 2>&1 | tee -a "${LOG}"

# Stage 4 (P2-1): 3.46M cross-arch R3 (DCN-V2 R3 & ESMM R3 x 5 seeds)
echo "--- [Stage 4/5] Cross-arch R3 (DCN-V2 / ESMM) $(date -Iseconds) ---" | tee -a "${LOG}"
"${PYTHON}" -u -c 'import sys, runpy; sys.modules["timm"]=None; sys.argv=["p3/ranking/run_cross_arch_r3.py"]+sys.argv[1:]; runpy.run_path("p3/ranking/run_cross_arch_r3.py", run_name="__main__")' \
  --out-dir "${OUT_DIR}" ${SMOKE_FLAG} ${RESUME} 2>&1 | tee -a "${LOG}"

# Stage 5 (P2-2): 10 concrete case studies + aggregated summary
echo "--- [Stage 5/5] Case studies & summary $(date -Iseconds) ---" | tee -a "${LOG}"
"${PYTHON}" -u p3/distill/export_p7_cases_and_summary.py \
  --out-dir "${OUT_DIR}" ${SMOKE_FLAG} 2>&1 | tee -a "${LOG}"

echo "=== [Phase 7] COMPLETE $(date -Iseconds) OUT_DIR=${OUT_DIR} ===" | tee -a "${LOG}"
