#!/usr/bin/env bash
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"

MODEL_DIR="${1:?Usage: serve_hf.sh <model_dir> [port=8801] [gpus=0] [served_name=mai-gym-9b]}"
PORT="${2:-8801}"
GPUS="${3:-0}"
SERVED_NAME="${4:-mai-gym-9b}"

mkdir -p "$PROJ/logs"
LOG="$PROJ/logs/serve_${PORT}.log"
PIDFILE="$PROJ/logs/serve_${PORT}.pid"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export USE_KERNELS=0

nohup "$PY" -u "$PROJ/scripts/serve_hf.py" \
  --model "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --gpus "$GPUS" > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDFILE"
echo "Started Multi-GPU HF server ($SERVED_NAME) PID=$PID on GPUs [$GPUS] port $PORT..."

for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "Server ready on http://127.0.0.1:${PORT}/v1 ($SERVED_NAME)"
    exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "ERROR: Server process exited prematurely. Check $LOG"
    tail -n 30 "$LOG" || true
    exit 1
  fi
  sleep 2
done
echo "ERROR: Timed out waiting for server on port $PORT"
exit 1
