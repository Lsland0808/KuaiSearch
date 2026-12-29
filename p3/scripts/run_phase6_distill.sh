#!/usr/bin/env bash
set -euo pipefail

SMOKE=0
RESUME=""
WAIT_TMUX=""
OUT_DIR="runs/phase6_distill"
PYTHON_LLM="${PYTHON_LLM:-/root/anaconda3/envs/PytorchMamba/bin/python}"
PYTHON_RANK="${PYTHON_RANK:-/root/anaconda3/envs/PytorchMamba/bin/python}"
OVERLAY_PYTHONPATH="/mnt/share/lixuanlin/project3/p6_overlay:/mnt/share/lixuanlin/project3/.venv/lib/python3.10/site-packages"
RANK_PYTHONPATH="/mnt/share/lixuanlin/project3/p6_overlay:/mnt/share/lixuanlin/project3/.venv/lib/python3.10/site-packages"
MODEL_15B="${MODEL_15B:-/mnt/share/lixuanlin/models/Qwen2.5-1.5B-Instruct}"
MODEL_3B="${MODEL_3B:-/mnt/share/lixuanlin/models/Qwen2.5-3B-Instruct}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --resume) RESUME="--resume"; shift ;;
    --wait-tmux) WAIT_TMUX="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/data" "${OUT_DIR}/reports" "${OUT_DIR}/cache" "${OUT_DIR}/checkpoints"

# Wait for previous GPU task if requested
if [[ -n "${WAIT_TMUX}" ]]; then
  echo "[Phase 6] Waiting for tmux session '${WAIT_TMUX}' to exit..."
  while tmux has-session -t "${WAIT_TMUX}" 2>/dev/null; do
    sleep 30
  done
  echo "[Phase 6] '${WAIT_TMUX}' finished. Proceeding!"
fi

# Enforce V100 sm_70 safe defaults
export VLLM_ATTENTION_BACKEND=XFORMERS
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${OVERLAY_PYTHONPATH}"

echo "=== [Phase 6] Mode: SMOKE=${SMOKE}, OUT_DIR=${OUT_DIR} ==="

# Stage 0: Unit tests
echo "--- [Stage 0] Running unit tests ---"
"${PYTHON_LLM}" -m pytest -v p3/distill/test_phase6.py

# Stage 1: Leak-free distillation dataset (full & compact schema)
SMOKE_N=0
if [[ "${SMOKE}" -eq 1 ]]; then
  SMOKE_N=200
fi
if [[ ! -f "${OUT_DIR}/data/.done" || -z "${RESUME}" ]]; then
  echo "--- [Stage 1] Building distillation datasets ---"
  "${PYTHON_LLM}" p3/distill/build_distill_data.py \
    --out-dir "${OUT_DIR}/data" \
    --tokenizer "${MODEL_3B}" \
    --smoke "${SMOKE_N}"
  touch "${OUT_DIR}/data/.done"
fi

# Stage 2: Dual-GPU V100 FP16 LoRA SFT (GPU 0: 1.5B, GPU 1: 3B)
echo "--- [Stage 2] Dual-GPU LoRA SFT (FP16) ---"
SMOKE_FLAG=""
VAL_MAX=500
if [[ "${SMOKE}" -eq 1 ]]; then
  SMOKE_FLAG="--smoke"
  VAL_MAX=50
fi

# Pair A: 1.5B compact (GPU 0) + 3B compact (GPU 1) in parallel
CUDA_VISIBLE_DEVICES=0 "${PYTHON_LLM}" p3/distill/train_lora_sft.py \
  --model-path "${MODEL_15B}" --schema-mode compact --tag qwen15b_compact \
  --data-dir "${OUT_DIR}/data" --out-dir "${OUT_DIR}" \
  --epochs 2 --batch-size 8 --grad-accum 4 --val-max-samples "${VAL_MAX}" \
  ${SMOKE_FLAG} ${RESUME} > "${OUT_DIR}/logs/train_qwen15b_compact.log" 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 "${PYTHON_LLM}" p3/distill/train_lora_sft.py \
  --model-path "${MODEL_3B}" --schema-mode compact --tag qwen3b_compact \
  --data-dir "${OUT_DIR}/data" --out-dir "${OUT_DIR}" \
  --epochs 2 --batch-size 8 --grad-accum 4 --val-max-samples "${VAL_MAX}" \
  ${SMOKE_FLAG} ${RESUME} > "${OUT_DIR}/logs/train_qwen3b_compact.log" 2>&1 &
PID1=$!

wait "${PID0}" "${PID1}"
echo "[Stage 2] Compact models finished."

if [[ "${SMOKE}" -eq 0 ]]; then
  # Pair B: 1.5B full (GPU 0) + 3B full (GPU 1) for full vs compact ablation
  CUDA_VISIBLE_DEVICES=0 "${PYTHON_LLM}" p3/distill/train_lora_sft.py \
    --model-path "${MODEL_15B}" --schema-mode full --tag qwen15b_full \
    --data-dir "${OUT_DIR}/data" --out-dir "${OUT_DIR}" \
    --epochs 2 --batch-size 8 --grad-accum 4 --val-max-samples "${VAL_MAX}" \
    ${RESUME} > "${OUT_DIR}/logs/train_qwen15b_full.log" 2>&1 &
  PID0=$!

  CUDA_VISIBLE_DEVICES=1 "${PYTHON_LLM}" p3/distill/train_lora_sft.py \
    --model-path "${MODEL_3B}" --schema-mode full --tag qwen3b_full \
    --data-dir "${OUT_DIR}/data" --out-dir "${OUT_DIR}" \
    --epochs 2 --batch-size 8 --grad-accum 4 --val-max-samples "${VAL_MAX}" \
    ${RESUME} > "${OUT_DIR}/logs/train_qwen3b_full.log" 2>&1 &
  PID1=$!

  wait "${PID0}" "${PID1}"
  echo "[Stage 2] Full-schema models finished."
  STUDENTS=(
    "qwen15b_compact:${OUT_DIR}/checkpoints/qwen15b_compact_fp16:compact"
    "qwen3b_compact:${OUT_DIR}/checkpoints/qwen3b_compact_fp16:compact"
    "qwen15b_full:${OUT_DIR}/checkpoints/qwen15b_full_fp16:full"
    "qwen3b_full:${OUT_DIR}/checkpoints/qwen3b_full_fp16:full"
  )
else
  STUDENTS=(
    "qwen15b_compact:${OUT_DIR}/checkpoints/qwen15b_compact_fp16:compact"
    "qwen3b_compact:${OUT_DIR}/checkpoints/qwen3b_compact_fp16:compact"
  )
fi

# Stage 3: V100 quantization diagnostic (vLLM FP16 vs HF FP16 vs bitsandbytes INT4)
echo "--- [Stage 3] V100 quantization diagnostic ---"
QUANT_N=200
QUANT_W=20
if [[ "${SMOKE}" -eq 1 ]]; then
  QUANT_N=20
  QUANT_W=5
fi
CUDA_VISIBLE_DEVICES=0 "${PYTHON_LLM}" p3/distill/bench_quant_v100.py \
  --models "${STUDENTS[@]:0:2}" \
  --n-queries "${QUANT_N}" --warmup "${QUANT_W}" \
  --out-json "${OUT_DIR}/reports/v100_quant_diagnostic.json"

# Stage 4: Train-only intent cache + 3-way Complexity Router sweep
echo "--- [Stage 4] Train-only intent cache & 3-way router sweep ---"
"${PYTHON_LLM}" p3/distill/intent_cache.py \
  --train-jsonl "${OUT_DIR}/data/full_schema_train.jsonl" \
  --out-dir "${OUT_DIR}/cache"

"${PYTHON_LLM}" p3/distill/router_pipeline.py \
  --cache-json "${OUT_DIR}/cache/train_intent_cache.json" \
  --out-json "${OUT_DIR}/reports/router_sweep.json"

# Stage 5a/c (LLM): Generate test intents + Protocol A (batch) & Protocol B (BS=1 TTFT/decode)
echo "--- [Stage 5] vLLM dual-protocol latency & intent generation ---"
ONLINE_N=200
if [[ "${SMOKE}" -eq 1 ]]; then
  ONLINE_N=20
fi
CUDA_VISIBLE_DEVICES=0 "${PYTHON_LLM}" p3/distill/bench_latency_e2e.py \
  --mode llm --students "${STUDENTS[@]}" \
  --out-dir "${OUT_DIR}" --online-n "${ONLINE_N}" --warmup "${QUANT_W}" --smoke "${SMOKE_N}"

# Stage 5c (Components): Real BS=1 Router, Cache, B4 retrieval, Three-State Filter/Relax
echo "--- [Stage 5] Component BS=1 latency (including real B4 retrieval) ---"
PYTHONPATH="${RANK_PYTHONPATH}" CUDA_VISIBLE_DEVICES=0 "${PYTHON_RANK}" -c \
  'import sys, runpy; sys.modules["timm"]=None; sys.argv=["p3/distill/bench_latency_e2e.py","--mode","components","--out-dir","'"${OUT_DIR}"'","--online-n","'"${ONLINE_N}"'","--warmup","'"${QUANT_W}"'","--smoke","'"${SMOKE_N}"'"]; runpy.run_path("p3/distill/bench_latency_e2e.py", run_name="__main__")'

# Stage 5a/5b: Recall/CSR + 10K Bootstrap + Frozen 5-seed D6/D7 4-pool Ranking
echo "--- [Stage 5] Recall/CSR & frozen 5-seed D6/D7 ranking evaluation ---"
PYTHONPATH="${RANK_PYTHONPATH}" CUDA_VISIBLE_DEVICES=0 "${PYTHON_RANK}" -c \
  'import sys, runpy; sys.modules["timm"]=None; sys.argv=["p3/distill/eval_phase6.py","--students"]+sys.argv[1:]; runpy.run_path("p3/distill/eval_phase6.py", run_name="__main__")' \
  "${STUDENTS[@]}" --out-dir "${OUT_DIR}" --smoke "${SMOKE_N}"

# Final Summary
echo "--- [Summary] Generating phase6_summary.{json,md} ---"
"${PYTHON_LLM}" p3/distill/summarize_phase6.py --out-dir "${OUT_DIR}"
echo "=== [Phase 6] ALL DONE (SMOKE=${SMOKE}) ==="
