#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproducible pipeline:
#   Stage 1: Generate 24-screen (392-target) short-task eval set
#   Stage 2: Generate 1,200-screen (11.7k-sample) source-driven SFT dataset
#   Stage 3: Zero-shot short-task evaluation
#   Stage 4: Multi-GPU BF16 LoRA fine-tuning + BF16 weight merge
#   Stage 5: Fine-tuned short-task evaluation
#   Stage 6: Long-task Harness v3 vs v2 vs Open-Loop paired evaluation

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"
TORCHRUN="${TORCHRUN_BIN:-torchrun}"
HTML="$PROJ/sim/hmi/index.html"
BASE_MODEL="${BASE_MODEL:-$PROJ/models/MAI-Gym-9B}"
MERGED_MODEL="${MERGED_MODEL:-$PROJ/models/MAI-Gym-9B-opencockpit-merged}"
LORA_OUT="$PROJ/runs/mai_lora_v1"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export USE_KERNELS=0

detect_free_gpus() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
    awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2+0 < 4000) print $1}' | \
    paste -sd',' -
}

stop_server() {
  local port="$1"
  local pf="$PROJ/logs/serve_${port}.pid"
  if [ -f "$pf" ]; then
    local pid
    pid=$(cat "$pf" || true)
    if [ -n "$pid" ]; then
      pkill -P "$pid" 2>/dev/null || true
      kill "$pid" 2>/dev/null || true
    fi
    rm -f "$pf"
  fi
  pkill -u "$USER" -f "[s]erve_hf.py.*--port ${port}" 2>/dev/null || true
  pkill -u "$USER" -f "[m]ultiprocessing.spawn" 2>/dev/null || true
  sleep 2
}

mkdir -p "$PROJ/logs" "$PROJ/runs" "$PROJ/data"

echo "[$(date -Is)] === STAGE 1: Generate Eval Screens (392 targets) ==="
if [ ! -f "$PROJ/data/eval_screens/screens.json" ]; then
  "$PY" "$PROJ/carbench/gen_eval_screens.py" --html "$HTML" --out "$PROJ/data/eval_screens"
fi

echo "[$(date -Is)] === STAGE 2: Generate Source-Driven SFT Data (1,200 screens) ==="
if [ ! -f "$PROJ/data/sft_v1/train.jsonl" ]; then
  "$PY" "$PROJ/carbench/gen_train_data.py" --html "$HTML" --out "$PROJ/data/sft_v1" --num-screens 1200 --workers 8
fi

FREE_GPUS=$(detect_free_gpus)
N_GPUS=$(echo "$FREE_GPUS" | awk -F',' '{print NF}')
WORKERS=$((N_GPUS * 2))

echo "[$(date -Is)] === STAGE 3: Zero-Shot Short-Task Eval (GPUs: $FREE_GPUS) ==="
if [ ! -f "$PROJ/runs/short_eval/mai_zeroshot_summary.json" ]; then
  bash "$PROJ/scripts/serve_hf.sh" "$BASE_MODEL" 8801 "$FREE_GPUS" mai-gym-9b
  "$PY" "$PROJ/carbench/eval_short.py" \
    --screens-dir "$PROJ/data/eval_screens" \
    --base-url http://127.0.0.1:8801/v1 \
    --model mai-gym-9b \
    --label mai_zeroshot \
    --out "$PROJ/runs/short_eval" \
    --conds clean,camera \
    --workers "$WORKERS"
  stop_server 8801
fi

echo "[$(date -Is)] === STAGE 4: ${N_GPUS}-GPU BF16 LoRA Fine-Tuning ==="
GRAD_ACCUM=$((16 / N_GPUS))
if [ "$GRAD_ACCUM" -lt 1 ]; then GRAD_ACCUM=1; fi
if [ ! -f "$MERGED_MODEL/config.json" ]; then
  CUDA_VISIBLE_DEVICES="$FREE_GPUS" "$TORCHRUN" --nproc_per_node="$N_GPUS" --master_port=29518 \
    "$PROJ/carbench/train_lora.py" \
    --model-dir "$BASE_MODEL" \
    --data-dir "$PROJ/data/sft_v1" \
    --out-dir "$LORA_OUT" \
    --merged-dir "$MERGED_MODEL" \
    --epochs 1 --max-steps 400 --batch-size 1 --grad-accum "$GRAD_ACCUM" \
    --lr 1.5e-4 --lora-r 32 --lora-alpha 64 --log-every 10 --save-every 200
fi

echo "[$(date -Is)] === STAGE 5 & 6: Fine-Tuned Short + Long Harness v3 Evaluation ==="
bash "$PROJ/scripts/serve_hf.sh" "$MERGED_MODEL" 8802 "$FREE_GPUS" mai-gym-9b-lora
trap 'stop_server 8802' EXIT

if [ ! -f "$PROJ/runs/short_eval/mai_lora_v1_summary.json" ]; then
  "$PY" "$PROJ/carbench/eval_short.py" \
    --screens-dir "$PROJ/data/eval_screens" \
    --base-url http://127.0.0.1:8802/v1 \
    --model mai-gym-9b-lora \
    --label mai_lora_v1 \
    --out "$PROJ/runs/short_eval" \
    --conds clean,camera \
    --workers "$WORKERS"
fi

"$PY" -u "$PROJ/harness/eval_v3_compare.py" \
  --html "$HTML" \
  --cases "$PROJ/benchmarks/cases_hard_v3.json" \
  --base-url http://127.0.0.1:8802/v1 \
  --model mai-gym-9b-lora \
  --out "$PROJ/runs/long_eval_v3_hard" \
  --groups V3,D,A \
  --perturbations clean,camera_drop15 \
  --planner hybrid \
  --workers "$N_GPUS"

"$PY" -u "$PROJ/harness/eval_v3_compare.py" \
  --html "$HTML" \
  --cases "$PROJ/benchmarks/cases_freeze_v1.json" \
  --base-url http://127.0.0.1:8802/v1 \
  --model mai-gym-9b-lora \
  --out "$PROJ/runs/long_eval_v3_freeze" \
  --groups V3,D \
  --perturbations clean,camera_drop15 \
  --planner hybrid \
  --workers "$N_GPUS"

stop_server 8802
echo "[$(date -Is)] === FULL PIPELINE COMPLETE ==="
