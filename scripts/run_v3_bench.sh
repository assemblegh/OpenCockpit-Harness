#!/usr/bin/env bash
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"
HTML="$PROJ/sim/hmi/index.html"
BASE_URL="${BASE_URL:-http://127.0.0.1:8802/v1}"
MODEL="${MODEL:-mai-gym-9b-lora}"
PLANNER="${PLANNER:-hybrid}"
WORKERS="${WORKERS:-4}"

echo "Running OpenCockpit Harness v3 benchmark against $BASE_URL (model=$MODEL, planner=$PLANNER)"

"$PY" -u "$PROJ/harness/eval_v3_compare.py" \
  --html "$HTML" \
  --cases "$PROJ/benchmarks/cases_hard_v3.json" \
  --base-url "$BASE_URL" \
  --model "$MODEL" \
  --out "$PROJ/runs/long_eval_v3_hard" \
  --groups V3,D,A \
  --perturbations clean,camera_drop15 \
  --planner "$PLANNER" \
  --workers "$WORKERS" \
  --resume

"$PY" -u "$PROJ/harness/eval_v3_compare.py" \
  --html "$HTML" \
  --cases "$PROJ/benchmarks/cases_freeze_v1.json" \
  --base-url "$BASE_URL" \
  --model "$MODEL" \
  --out "$PROJ/runs/long_eval_v3_freeze" \
  --groups V3,D \
  --perturbations clean,camera_drop15 \
  --planner "$PLANNER" \
  --workers "$WORKERS" \
  --resume
